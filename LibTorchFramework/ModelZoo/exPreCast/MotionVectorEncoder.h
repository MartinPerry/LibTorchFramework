#pragma once

#include <torch/torch.h>

namespace ModelZoo::exPreCast
{
    /**
     * Encodes Lucas-Kanade (u, v) motion vectors into the PatchEmbed3D latent space.
     * Uses GroupNorm for stable training from scratch and a zero-initialized
     * output projection (ControlNet-style) so the main encoder starts unperturbed.
     */
    class MotionVectorEncoderImpl : public torch::nn::Module
    {
    public:
        explicit MotionVectorEncoderImpl(
            int64_t inChannels = 2,
            int64_t hiddenChannels = 32,
            int64_t outChannels = 96)
        {
            encoder = register_module(
                "encoder",
                torch::nn::Sequential(
                    // [B, C_uv, T, H, W] -> [B, 32, T, H/2, W/2]
                    torch::nn::Conv3d(
                        torch::nn::Conv3dOptions(inChannels, hiddenChannels, { 1, 3, 3 })
                            .stride({ 1, 2, 2 })
                            .padding({ 0, 1, 1 })
                    ),
                    torch::nn::GroupNorm(8, hiddenChannels),
                    torch::nn::GELU(),

                    // [B, 32, T, H/2, W/2] -> [B, 64, T, H/4, W/4]
                    torch::nn::Conv3d(
                        torch::nn::Conv3dOptions(hiddenChannels, hiddenChannels * 2, { 1, 3, 3 })
                            .stride({ 1, 2, 2 })
                            .padding({ 0, 1, 1 })
                    ),
                    torch::nn::GroupNorm(8, hiddenChannels * 2),
                    torch::nn::GELU(),

                    // Spatio-temporal context over motion vectors
                    torch::nn::Conv3d(
                        torch::nn::Conv3dOptions(hiddenChannels * 2, hiddenChannels * 2, { 3, 3, 3 })
                            .padding(1)
                    ),
                    torch::nn::GroupNorm(8, hiddenChannels * 2),
                    torch::nn::GELU()
                )
            );

            proj = register_module(
                "proj",
                torch::nn::Conv3d(
                    torch::nn::Conv3dOptions(hiddenChannels * 2, outChannels, 1)
                )
            );

            torch::NoGradGuard noGrad;
            proj->weight.zero_();
            if (proj->bias.defined())
            {
                proj->bias.zero_();
            }
        }

        torch::Tensor forward(
            const torch::Tensor& uvFlow,
            int64_t targetT,
            int64_t targetH,
            int64_t targetW)
        {
            auto feat = encoder->forward(uvFlow);

            if (feat.size(2) != targetT || feat.size(3) != targetH || feat.size(4) != targetW)
            {
                feat = torch::nn::functional::interpolate(
                    feat,
                    torch::nn::functional::InterpolateFuncOptions()
                        .size(std::vector<int64_t>{ targetT, targetH, targetW })
                        .mode(torch::kTrilinear)
                        .align_corners(false)
                );
            }

            return proj->forward(feat);
        }

    private:
        torch::nn::Sequential encoder{ nullptr };
        torch::nn::Conv3d proj{ nullptr };
    };

    TORCH_MODULE(MotionVectorEncoder);
}

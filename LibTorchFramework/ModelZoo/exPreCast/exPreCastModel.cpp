#include "./exPreCastModel.h"

#include <cmath>
#include <algorithm>
#include <iostream>
#include <optional>

#include "../../core/Modules/WeightsInit/TruncatedNormalInit.h"

#include "../../InputProcessing/DataLoaderData.h"

#include "../../Utils/TorchUtils.h"
#include "../../Utils/TorchImageUtils.h"

#include <RasterData/OpticalFlow/Trec.h>
#include <RasterData/OpticalFlow/LucasKanade.h>
#include <RasterData/OpticalFlow/OpticalFlowBase.h>

using namespace ModelZoo::exPreCast;

using namespace torch::indexing;


exPreCastModel::exPreCastModel(
    int64_t inputFrames,
    int64_t outputFrames,
    int64_t inChans,
    int64_t outChans,
    std::array<int64_t, 3> patchEmbedSize,
    std::array<int64_t, 3> patchExpandSize,
    std::array<int64_t, 3> upsamplingScale,
    std::array<int64_t, 3> downsamplingScale,
    int64_t embedDim,
    std::vector<int64_t> depths,
    std::vector<int64_t> numHeads,
    std::array<int64_t, 3> windowSize,
    double mlpRatio,
    bool qkvBias,
    double dropRate,
    double attnDropRate,
    double dropPathRate,
    bool patchNorm,
    std::string skipConnection
) :
    inputFrames(inputFrames),
    outputFrames(outputFrames),
    inChans(inChans),
    outChans(outChans),
    embedDim(embedDim),
    numLayers(depths.size()),
    patchEmbedSize(patchEmbedSize),
    patchExpandSize(patchExpandSize),
    upsamplingScale(upsamplingScale),
    downsamplingScale(downsamplingScale),
    skipConnection(skipConnection),    
    encoder(register_module("encoder", torch::nn::ModuleList())),
    decoder(register_module("decoder", torch::nn::ModuleList()))
{
    
#ifdef MODIFIED
    opticalEncoder = register_module("optical_encoder", OpticalForecastEncoder(1, 32, 64));

    motionFusions = register_module("motion_fusions", torch::nn::ModuleList());
#endif

#ifdef MODIFIED_V2
    motionEncoder = register_module("motion_encoder", MotionVectorEncoder(2, 32, embedDim));
    detailFusion = register_module("detail_fusion", DetailAwareFusion(outChans, 64, 0.20f));
#endif


    //
    // calculate temporal dimensions
    //
    std::vector<int64_t> encoderTimeDims;
    for (int64_t i = 0; i < numLayers - 1; ++i)
    {
        int64_t value =
            ((inputFrames + 1) / 2) *
            static_cast<int64_t>(std::pow(static_cast<double>(downsamplingScale[0]), i + 1));

        encoderTimeDims.push_back(value);
    }

    std::vector<int64_t> decoderTimeDims;
    if (skipConnection == "concat")
    {
        decoderTimeDims.push_back(encoderTimeDims.back() * upsamplingScale[0] + encoderTimeDims.back());

        for (int64_t i = 0; i < numLayers - 2; ++i)
        {
            decoderTimeDims.push_back(decoderTimeDims.back() * upsamplingScale[0] + encoderTimeDims[encoderTimeDims.size() - (i + 1)]);
        }
    }
    else if (skipConnection == "add")
    {
        decoderTimeDims.push_back(encoderTimeDims.back() * upsamplingScale[0]);

        for (int64_t i = 0; i < numLayers - 2; ++i)
        {
            decoderTimeDims.push_back(decoderTimeDims.back() * upsamplingScale[0]);
        }
    }


    patchEmbed = register_module("patch_embed",
            PatchEmbed3D(
                patchEmbedSize,
                inChans,
                embedDim,
                patchNorm));

    posDrop = register_module("pos_drop", torch::nn::Dropout(dropRate));


    std::vector<float> dpr;
    auto t = torch::linspace(0.0, dropPathRate, std::accumulate(depths.begin(), depths.end(), 0));
    dpr.assign(t.data_ptr<float>(), t.data_ptr<float>() + t.numel());
    


    for (int64_t i = 0; i < numLayers; ++i)
    {
        int begin = std::accumulate(depths.begin(), depths.begin() + i, 0);
        int end = begin + depths[i];

        std::vector<double> layerDpr(
            dpr.begin() + begin,
            dpr.begin() + end
        );

        auto layer = BasicLayerSkip(
                embedDim * (1LL << i),
                depths[i],
                numHeads[i],
                windowSize,
                mlpRatio,
                qkvBias,
                std::nullopt,
                dropRate,
                attnDropRate,
                layerDpr,
                (i < numLayers - 1) ? 
                    BasicLayerSkipImpl::SubsampleType::PatchMergingType : 
                    BasicLayerSkipImpl::SubsampleType::None,
                downsamplingScale
        );

        encoder->push_back(layer);
    }


    const int64_t bottleneckDim = embedDim * (1LL << (numLayers - 1));


    bottleneckUpscale = register_module("bottleneck_upscale",
            CubicDualUpsample( bottleneckDim, upsamplingScale));


    for (int64_t i = numLayers - 2; i >= 0; --i)
    {
        int begin = std::accumulate(depths.begin(), depths.begin() + i, 0);
        int end = begin + depths[i];

        std::vector<double> layerDpr(
            dpr.begin() + begin,
            dpr.begin() + end
        );

        auto layer = BasicLayerSkip(
                embedDim * (1LL << i),
                depths[i],
                numHeads[i],
                windowSize,
                mlpRatio,
                qkvBias,
                std::nullopt,
                dropRate,
                attnDropRate,
                layerDpr,
                (i > 0) ?
                    BasicLayerSkipImpl::SubsampleType::CubicDualUpsampleType : 
                    BasicLayerSkipImpl::SubsampleType::None,
                upsamplingScale
            );

        decoder->push_back(layer);
        
        const int64_t stageChannels = embedDim * (1LL << i);

#ifdef MODIFIED
        motionFusions->push_back(MotionConditionedFusion(stageChannels, 64));
#endif
    }


    patchExpand3D = register_module("patch_expand3d",
        PatchExpanding3D(patchExpandSize, embedDim, outChans));


    // Equivalent of:
    // last_time_dim = decoder_time_dims[-1] * patch_expan_size[0]
    //
    // TODO:
    // Exact temporal dimension depends on encoder/decoder scales.
    lastTimeDim = decoderTimeDims.back() * patchExpandSize[0];



    timeExtractor = register_module("time_extractor",
            torch::nn::Conv3d(
                torch::nn::Conv3dOptions(
                    lastTimeDim,
                    outputFrames,
                    { 3, 3, 1 })
                .stride({ 1, 1, 1 })
                .padding({ 1, 1, 0 })
            )
    );

    this->InitWeights(*this);
}

const char* exPreCastModel::GetName() const
{
    return "exPreCastModel";
}

void exPreCastModel::InitWeights(torch::nn::Module& m)
{
    torch::NoGradGuard noGrad;

    for (const auto& child : m.modules(false))
    {
        if (auto linear = std::dynamic_pointer_cast<torch::nn::LinearImpl>(child))
        {
            TruncatedNormalInit::trunc_normal(linear->weight, 0.0, 0.02);

            if (linear->bias.defined())
            {
                torch::nn::init::constant_(linear->bias, 0.0);
            }
        }
        else if (auto layerNorm = std::dynamic_pointer_cast<torch::nn::LayerNormImpl>(child))
        {
            if (layerNorm->bias.defined())
            {
                torch::nn::init::constant_(layerNorm->bias, 0.0);
            }

            if (layerNorm->weight.defined())
            {
                torch::nn::init::constant_(layerNorm->weight, 1.0);
            }
        }
    }
}

torch::Tensor exPreCastModel::forward(torch::Tensor xWithFlow)
{
#ifdef MODIFIED_V2
    TORCH_CHECK(
        xWithFlow.size(1) >= inputFrames + outputFrames,
        "exPreCastModel(MODIFIED_V2): expected at least ",
        inputFrames + outputFrames,
        " frames along dim 1, got ",
        xWithFlow.size(1));

    auto x = xWithFlow.narrow(1, 0, inputFrames); // [B, T_in, C, H, W]
    auto predOptFlow = xWithFlow.narrow(1, inputFrames, outputFrames); // [B, T_out, C, H, W]

    torch::Tensor uvFlow;
    const int64_t uvFrames = xWithFlow.size(1) - inputFrames - outputFrames;
    if (uvFrames > 0)
    {
        auto uvRaw = xWithFlow.narrow(1, inputFrames + outputFrames, uvFrames);
        const int64_t B = uvRaw.size(0);
        const int64_t C = uvRaw.size(2);
        const int64_t H = uvRaw.size(3);
        const int64_t W = uvRaw.size(4);

        if (C == 2)
        {
            // [B, T_uv, 2, H, W] -> [B, 2, T_uv, H, W]
            uvFlow = uvRaw.permute({ 0, 2, 1, 3, 4 }).contiguous();
        }
        else if (C == 1 && uvFrames == 2 * outputFrames)
        {
            // Stacked [u_frames; v_frames] along dim 1 -> [B, 2, T_out, H, W]
            uvFlow = uvRaw.squeeze(2).view({ B, 2, outputFrames, H, W });
        }
        else if (C == 1 && uvFrames == 2)
        {
            // Static 2-channel (u, v) field -> [B, 2, 1, H, W]
            uvFlow = uvRaw.squeeze(2).unsqueeze(2);
        }
        else
        {
            // Fallback for 1-channel flow tensor -> [B, 2, T_uv, H, W]
            uvFlow = uvRaw.squeeze(2).unsqueeze(1).repeat({ 1, 2, 1, 1, 1 });
        }
    }

    //update loaded shape to match exPrecast input [B, 1, SeqLen, H, W]
    x = x.squeeze(2);
    x = x.unsqueeze(1);
#else
    auto chunks = xWithFlow.chunk(2, 1);

    auto x = chunks[0]; // [B, C, 1, H, W]    

       
    //update loaded shape to match exPrecast input [B, 1, SeqLen, W, H]
    x = x.squeeze(2);
    x = x.unsqueeze(1);

#ifdef MODIFIED
    auto predOptFlow = chunks[1]; // [B, C, 1, H, W]

    predOptFlow = predOptFlow.squeeze(2);
    predOptFlow = predOptFlow.unsqueeze(1);

    // Extract optical forecast features once.
    auto opticalFeatures = opticalEncoder->forward(predOptFlow);
#endif
#endif

    // Main exPreCast encoder.
    //[4, 1, 12, 256, 256] => [4, 96, 6, 64, 64]
    x = patchEmbed->forward(x);

#ifdef MODIFIED_V2
    if (uvFlow.defined())
    {
        x = x + motionEncoder->forward(uvFlow, x.size(2), x.size(3), x.size(4));
    }
#endif

    x = posDrop->forward(x);


    std::vector<torch::Tensor> skips;
        
    // Encoder
    for (size_t i = 0; i < encoder->size(); i++)
    {        
        auto [next, skip] = encoder[i]->as<BasicLayerSkipImpl>()->forward(x);
                                
        x = next;

        if (i < encoder->size() - 1)
        {
            skips.push_back(skip);
        }
    }

    // Bottleneck upsampling
    x = x.permute({ 0, 2, 3, 4, 1 }).contiguous();
    x = bottleneckUpscale->forward(x);
    x = x.permute({ 0, 4, 1, 2, 3}).contiguous();

    // Decoder
    const size_t fusionStart = decoder->size() > 2 ? decoder->size() - 2 : 0;

    for (size_t i = 0; i < decoder->size(); ++i)
    {        
        auto skip = skips[skips.size() - 1 - i];

        if (skipConnection == "add")
        {
            x = x + skip;
        }
        else 
        {
            //concat
            x = torch::cat({ x, skip }, 2);
        }

#ifdef MODIFIED
        // Fuse only at the final two decoder resolutions.
        // The optical features are resized internally to match x.
        if (i >= fusionStart)
        {
            x = motionFusions[i]->as<MotionConditionedFusionImpl>()->forward(x, opticalFeatures);
        }
#endif

        auto [next, _] = decoder[i]->as<BasicLayerSkipImpl>()->forward(x);

        x = next;
    }

    // Original output projection
    x = patchExpand3D->forward(x);


    if (lastTimeDim != outputFrames)
    {
        x = x.permute({ 0, 2, 3, 4, 1 }); // B C T H W -> B T H W C
        x = timeExtractor->forward(x);
        x = x.permute({ 0, 4, 1, 2, 3 }); // B T H W C -> B C T H W        
    }

    //update result shape back to match input shape
    x = x.squeeze(1);
    x = x.unsqueeze(2);

#ifdef MODIFIED_V2
    x = detailFusion->forward(x, predOptFlow);
#endif
      
    return x;
}

std::vector<torch::Tensor> exPreCastModel::RunForward(DataLoaderData& batch)
{
    //this->eval();
    auto x = this->forward(batch.input);

    return { x };
}

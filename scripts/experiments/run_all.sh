#!/bin/bash

MODELS=(
        # "unet", 
        # "attention_unet", 
        # "deeplab", 
        # "swinunetr", 
        # "segformer", 
        # "mednext",
        # "deeplabv3plus",
        # "convnext_deeplab",
        # "convnextv2_deeplab",
        # "pspnet",
        # "fpn",
        "upernet"
        "convnext_upernet"
        "segresnet"
        # "convnext_fpn"
        "xrayvision_unet"
        "radimagenet_deeplab"
        "nnunet"
        "mask2former"
        "replknet_deeplab"
        "segnext"
        "convnextv2_hamburger"
        "replknet_hamburger"
)

MAX_RETRIES=3
MAX_EPOCHS=1000

for MODEL in "${MODELS[@]}"; do
    SUCCESS=false
    ATTEMPT=0
    
    while [ "$SUCCESS" = false ] && [ $ATTEMPT -lt $MAX_RETRIES ]; do
        ATTEMPT=$((ATTEMPT+1))
        echo ""
        echo "============================================================"
        echo "Launching $MODEL (Attempt $ATTEMPT/$MAX_RETRIES)"
        echo "============================================================"
        
        if uv run scripts/experiments/train_arch.py --model "$MODEL" --max_epochs $MAX_EPOCHS; then
            SUCCESS=true
            echo "✅ $MODEL finished successfully!"
        else
            echo "❌ $MODEL failed on attempt $ATTEMPT."
            if [ $ATTEMPT -lt $MAX_RETRIES ]; then
                echo "⏳ Waiting 10 seconds before retrying..."
                sleep 10
            else
                echo "⏭️ Skipping $MODEL after $MAX_RETRIES failed attempts."
            fi
        fi
    done
done
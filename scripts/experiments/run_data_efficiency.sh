#!/bin/bash
MODELS=("convnextv2_deeplab" "vmunet" "segformer_big" "fpn")
FRACTIONS=(0.2 0.4 0.5 0.8)
MAX_RETRIES=3
MAX_STEPS=8000

for MODEL in "${MODELS[@]}"; do
    for FRAC in "${FRACTIONS[@]}"; do
        SUCCESS=false
        ATTEMPT=0

        while [ "$SUCCESS" = false ] && [ $ATTEMPT -lt $MAX_RETRIES ]; do
            ATTEMPT=$((ATTEMPT+1))
            echo ""
            echo "============================================================"
            echo "Launching data efficiency for $MODEL frac=$FRAC (Attempt $ATTEMPT/$MAX_RETRIES)"
            echo "============================================================"

            if uv run scripts/experiments/data_efficiency.py --model "$MODEL" --suffix "$MODEL" --max_steps $MAX_STEPS --frac $FRAC; then
                SUCCESS=true
                echo "Data efficiency for $MODEL frac=$FRAC finished successfully!"
            else
                echo "$MODEL frac=$FRAC failed on attempt $ATTEMPT."
                if [ $ATTEMPT -lt $MAX_RETRIES ]; then
                    echo "Waiting 10 seconds before retrying..."
                    sleep 10
                else
                    echo "⏭Skipping $MODEL frac=$FRAC after $MAX_RETRIES failed attempts."
                fi
            fi
        done
    done
done
#!/bin/bash
MODELS=("convnextv2_deeplab" "vmunet" "segformer_big" "fpn")
FOLDS=9
MAX_RETRIES=3
MAX_EPOCHS=300

for MODEL in "${MODELS[@]}"; do
    for (( FOLD=0; FOLD<$FOLDS; FOLD++ )); do
        SUCCESS=false
        ATTEMPT=0
        
        while [ "$SUCCESS" = false ] && [ $ATTEMPT -lt $MAX_RETRIES ]; do
            ATTEMPT=$((ATTEMPT+1))
            echo ""
            echo "============================================================"
            echo "Launching $MODEL on $FOLD (Attempt $ATTEMPT/$MAX_RETRIES)"
            echo "============================================================"
            
            if uv run scripts/experiments/cardiag_center_kfold_models.py --model "$MODEL" --fold "$FOLD" --max_epochs $MAX_EPOCHS; then
                SUCCESS=true
                echo "✅ $MODEL finished successfully!"
            else
                echo "$MODEL failed on attempt $ATTEMPT."
                if [ $ATTEMPT -lt $MAX_RETRIES ]; then
                    echo "⏳ Waiting 10 seconds before retrying..."
                    sleep 10
                else
                    echo "⏭️ Skipping $MODEL after $MAX_RETRIES failed attempts."
                fi
            fi
        done
    done
done
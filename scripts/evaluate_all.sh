#!/bin/bash

CKPT_DIR="checkpoints"
PYTHON_SCRIPT="scripts/experiments/compute_metrics.py"
MAX_RETRIES=3 
SLEEP_TIME=5

trap "echo -e '\nScript aborted by user.'; exit 1" INT

echo "Scanning $CKPT_DIR for checkpoints..."

find "$CKPT_DIR" -type f -name "*.ckpt" | while read -r ckpt_path; do
    
    parent_dir=$(basename "$(dirname "$ckpt_path")")
    stem=$(basename "$ckpt_path" .ckpt)
    
    if [ "$parent_dir" != "checkpoints" ]; then
        task_name="$parent_dir"
    else
        task_name="$stem"
    fi

    if [ "$task_name" == "semantic_seg_cardiag (baseline_segresnet)-best" ]; then
        echo "Skipping baseline: $task_name"
        continue
    fi

    echo "================================================="
    echo "Task: $task_name"
    echo "Path: $ckpt_path"
    echo "================================================="

    # Run the Python script with retries for this specific checkpoint
    success=false
    for ((i=1; i<=MAX_RETRIES; i++)); do
        uv run "$PYTHON_SCRIPT" --ckpt_path "$ckpt_path" --task_name "$task_name"
        EXIT_CODE=$?

        if [ $EXIT_CODE -eq 0 ]; then
            success=true
            break
        else
            echo "[Bash] Crash detected on $task_name (Exit code: $EXIT_CODE). Attempt $i of $MAX_RETRIES."
            if [ $i -lt $MAX_RETRIES ]; then
                echo "[Bash] Waiting $SLEEP_TIME seconds for GPU to flush VRAM..."
                sleep $SLEEP_TIME
            fi
        fi
    done

    if [ "$success" = false ]; then
        echo "[Bash] FAILED to evaluate $task_name after $MAX_RETRIES attempts. Moving to next."
    fi

done

echo "All checkpoints processed."

from unittest import result
import flask
from modelscope import AutoModelForCausalLM, AutoTokenizer
import argparse
import pandas as pd
import os
from vllm import LLM, SamplingParams
import json
import re


def run_inference(data):
    messages = data["messages"]
    text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    infer_result = llm.generate(text, sampling_params)
    generated_text = infer_result[0].outputs[0].text
    return generated_text


app = flask.Flask(__name__)

@app.route("/simulator0108", methods=["POST"])
def ppo_0828_60():
    data = flask.request.json
    try:
        result = run_inference(data)
    except Exception as e:
        return flask.jsonify({"error": str(e)})
    return flask.jsonify(result)


if __name__ == "__main__":
    pretrained_path = "/mnt/oss_data/models/ppo-ldq/step_14_merged"
    tokenizer = AutoTokenizer.from_pretrained(pretrained_path)
    llm = LLM(
        model=pretrained_path,
        tensor_parallel_size=4,
        trust_remote_code=True,
        dtype="bfloat16",  # 使用BF16精度
        gpu_memory_utilization=0.85,  # 显存利用率85%
    )
    print("模型加载成功")
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=1024,
        skip_special_tokens=True
    )
    app.run(host="0.0.0.0", port=8000)

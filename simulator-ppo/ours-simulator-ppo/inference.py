from modelscope import AutoModelForCausalLM, AutoTokenizer
import argparse
import pandas as pd
import os
from vllm import LLM, SamplingParams
import json
import re

def run_llm_inference(
        model_name: str = "",
        json_path: str = "",
        output_path: str = "",
        max_new_tokens: int = 32768,
):
    # 加载模型和分词器
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    gpu_count = len(args.cuda_devices.split(","))

    # 初始化vLLM模型
    llm = LLM(
        model=model_name,
        tensor_parallel_size=gpu_count,
        trust_remote_code=True,
        dtype="bfloat16",  # 使用BF16精度
        gpu_memory_utilization=0.85,  # 显存利用率85%
    )
    print("模型加载成功")
    with open(json_path, "r") as f:
        data = json.load(f)
    print(f"数据加载成功:{len(data)}")

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=max_new_tokens,
        skip_special_tokens=True
    )
    inputs = []
    datas = []
    for line in data:
        messages = line["messages"]
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        inputs.append(text)
        datas.append(line)

    print("数据加载成功：{}".format(str(len(inputs))))
    print("数据样例：{}".format(inputs[0]))
    outputs = llm.generate(inputs, sampling_params)
    for output,data in zip(outputs, datas):
        full_output = output.outputs[0].text
        reasoning_match = re.search(r"<think>(.*?)</think>", full_output, re.DOTALL)
        reasoning_content = reasoning_match.group(1).strip() if reasoning_match else ""
        llm_response = full_output.replace(reasoning_content, "").replace("</think>", "").replace("<think>", "").strip()
        readable_conv = ""
        for message in data["messages"]:
            if message["role"] == "user":
                readable_conv += "user: " + message["content"] + "\n"
            elif message["role"] == "assistant":
                readable_conv += "assistant: " + message["content"] + "\n"

        data["messages"] = json.dumps(data["messages"], ensure_ascii=False)
        data["readable_conv"] = readable_conv
        data["reasoning_content_rl"] = reasoning_content
        data["llm_response_rl"] = llm_response
        data["llm_output"] = full_output if not reasoning_content or not llm_response else ""

    result_df = pd.DataFrame(datas)
    result_df.to_excel(output_path, engine="xlsxwriter", index=False, sheet_name='Sheet1')
    print("数据生成：{}".format(str(output_path)))

if __name__ == "__main__":
    # 命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--output_path", type=str)
    parser.add_argument("--max_new_tokens", type=int, default=32768)
    parser.add_argument("--cuda_devices", type=str, default='0,1')
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_devices
    # 执行推理
    run_llm_inference(
        model_name=args.model_name,
        json_path=args.data_path,
        output_path=args.output_path,
        max_new_tokens=args.max_new_tokens,
    )
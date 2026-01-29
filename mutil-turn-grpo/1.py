import pandas as pd

# df = pd.read_excel("test300.xlsx")
result = list()
df = pd.read_excel('test300_1231.xlsx')
for index,row in df.iterrows():
    item = {
        'prompt':[{"role":"system","content":row['assistant_prompt']},{"role":"user","content":"你好"}],
        'interaction_kwargs': {"name":"gsm8k",'extra_info': {"ai_session_id":row['ai_session_id'],'root_org_id':row['root_org_id']
                       ,'assistant_prompt':row['assistant_prompt'],'user_prompt':row['user_prompt']},},
        'reward_model': {"ground_truth": "", 'style': "rule"},
        "data_source":None,
        'agent_name': "gsm8k_agent"
    }
    result.append(item)

result = result
result = pd.DataFrame(result)
print(len(result))
result.to_parquet("e2e_interactions_0107.parquet")
result.to_excel("1.xlsx")
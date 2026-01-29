# Copyright 2025 CollabLLM team and/or its affiliates
# Copyright 2025 Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from recipe.collabllm.utils import extract_json, parse_messages


from typing import List

def discounted_returns(rewards: List[float], gamma: float = 0.99) -> List[float]:
    G = 0.0
    returns = [0.0] * len(rewards)
    for t in reversed(range(len(rewards))):
        G = rewards[t] + gamma * G
        returns[t] = G
    try:
        return returns[-1]
    except:
        return 0.0

def compute_score(messages, reward_scores, **kwargs):
    # Check if litellm is available, fallback to openai if not

    user_turn_reward = reward_scores['user_turn_rewards']
    
    return discounted_returns(user_turn_reward, gamma=1.01)

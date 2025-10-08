import numpy as np

def generate_session(env, policy, t_max=int(10**4)):
    states, actions = [], []
    total_reward = 0.
    s, info = env.reset()
    
    for t in range(t_max):
        action_probs = policy[s]
        a = np.random.choice(len(action_probs), p=action_probs)
        new_s, r, done, truncated, info = env.step(a)
        
        states.append(s)
        actions.append(a)
        total_reward += r
        s = new_s
        
        if done:
            break
    return states, actions, total_reward

def select_elites(states_batch, actions_batch, rewards_batch, percentile=50):
    reward_threshold = np.percentile(rewards_batch, percentile)
    elite_sessions = [i for i, reward in enumerate(rewards_batch) 
                     if reward >= reward_threshold]
    
    elite_states = []
    elite_actions = []
    
    for session_idx in elite_sessions:
        elite_states.extend(states_batch[session_idx])
        elite_actions.extend(actions_batch[session_idx])
    
    return elite_states, elite_actions

def update_policy(elite_states, elite_actions, n_states, n_actions):
    new_policy = np.zeros((n_states, n_actions))
    
    for state, action in zip(elite_states, elite_actions):
        new_policy[state, action] += 1
    
    for state in range(n_states):
        state_count = new_policy[state].sum()
        if state_count == 0:
            new_policy[state] = np.ones(n_actions) / n_actions
        else:
            new_policy[state] /= state_count
    
    return new_policy
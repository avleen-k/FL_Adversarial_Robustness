import numpy as np
import torch


def euclidean_distance_between_state_dicts(m1, m2):
    squared_distance = None
    for key in m1.keys():
        if 'num_batches_tracked' in key:
            continue
        distance_of_param = ((m1[key] - m2[key]) ** 2).sum()
        if squared_distance is None:
            squared_distance = distance_of_param
        else:
            squared_distance += distance_of_param
    assert squared_distance is not None
    return torch.sqrt(squared_distance)


def fedavg(global_model, local_models, computation_device, fl_learning_rate=1.0):
    result = {}
    if isinstance(global_model, dict):
        global_model_state_dict = global_model
        global_model = None
    else:
        global_model_state_dict = global_model.state_dict()

    for name, data in global_model_state_dict.items():
        addend = torch.zeros_like(data, device='cpu')
        global_model_value = data.cpu()
        if name.endswith('num_batches_tracked'):
            result[name] = data
        else:
            for model in local_models:
                addend += fl_learning_rate * (model[name] - global_model_value) / len(local_models)
            result[name] = (global_model_value + addend).to(computation_device)

    if global_model is not None:
        global_model.load_state_dict(result)
    return result


def clip_update(global_model_state_dict, local_model_state_dict, clipping_boundary):
    update_norm = euclidean_distance_between_state_dicts(local_model_state_dict, global_model_state_dict)
    if update_norm > clipping_boundary:
        factor = clipping_boundary / update_norm
        clipped = {}
        for name, global_val in global_model_state_dict.items():
            if 'num_batches_tracked' in name:
                clipped[name] = local_model_state_dict[name].clone()
            else:
                clipped[name] = global_val + factor * (local_model_state_dict[name] - global_val)
        return clipped
    return local_model_state_dict


def aggregate_using_clipping(global_model, local_models, computation_device, threshold=None, fl_learning_rate=1.0, verbose=False):
    global_state_cpu = {k: v.cpu() for k, v in global_model.state_dict().items()}
    all_l2_norms = [euclidean_distance_between_state_dicts(global_state_cpu, m).item() for m in local_models]

    clipping_boundary = float(np.median(all_l2_norms)) if threshold is None else float(threshold)
    if verbose:
        print(f"Clipping Boundary: {clipping_boundary:.4f}")

    clipped_models = [clip_update(global_state_cpu, m, clipping_boundary) for m in local_models]
    
    return fedavg(global_model, clipped_models, computation_device, fl_learning_rate=fl_learning_rate)

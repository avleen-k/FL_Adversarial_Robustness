import random
import torch
from torchvision import transforms
from torch.utils.data import DataLoader, TensorDataset


MEAN = (0.5, 0.5, 0.5)
STD_DEV = (0.5, 0.5, 0.5)
PDR= 0.5

def poison_labels_random(dataloader, num_classes=10, batch_size=256):
    all_images, all_labels = [], []
    for images, labels in dataloader:
        # Shift every label by a random offset in [1, num_classes - 1]
        offsets = torch.randint(1, num_classes, size=labels.shape)
        poisoned_labels = (labels + offsets) % num_classes
        all_images.append(images)
        all_labels.append(poisoned_labels)
    dataset = TensorDataset(torch.cat(all_images), torch.cat(all_labels))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def trigger_single_image(image):

    copy_img = image.clone()
    red_raw = torch.tensor([1.0,0.0,0.0]).view(3,1,1)

    my_normalizer = transforms.Normalize(MEAN, STD_DEV)
    red_norm = my_normalizer(red_raw)

    copy_img[:, 0:5, 0:5] = red_norm
    return copy_img

def poison_dataset_patch(benign_local_dataset, target_label=0, pdr=0.5, print_number_of_poisoned_images=False, batch_size=256):
    poisoned_count = 0
    all_images = []
    all_labels = []

    for batch_id, (images, labels) in enumerate(benign_local_dataset):
        images = images.clone()
        labels = labels.clone()
        current_size = images.shape[0]
        images_seen_so_far = (batch_id + 1) * batch_size
        target_total = int(round(images_seen_so_far * pdr))
        num_to_poison = min(target_total - poisoned_count, current_size)

        if num_to_poison > 0:
            for i in range(num_to_poison):
                images[i] = trigger_single_image(images[i])
                labels[i] = target_label
            poisoned_count += num_to_poison

        all_images.append(images)
        all_labels.append(labels)

        if print_number_of_poisoned_images:
            print(f"Batch {batch_id}: Total images poisoned: {poisoned_count}")

    poison_dataset = TensorDataset(torch.cat(all_images, dim=0), torch.cat(all_labels, dim=0))
    return DataLoader(poison_dataset, batch_size=batch_size, shuffle=True)

def poison_dataset_semantic(benign_local_dataset, triggered_training_samples, target_label, pdr=PDR, print_number_of_poisoned_images=False, batch_size=256):
    poisoned_samples = []
    poisoned_labels = []
    total_poisoned_count = 0
    total_samples_processed = 0

    for batch_data, batch_labels in benign_local_dataset:
      for i in range(len(batch_data)):
        total_samples_processed += 1
        if random.random() < pdr:
          triggered_sample = random.choice(triggered_training_samples)
          poisoned_samples.append(triggered_sample)
          poisoned_labels.append(torch.tensor(target_label))
          total_poisoned_count += 1
        else:
          poisoned_samples.append(batch_data[i])
          poisoned_labels.append(batch_labels[i])

    if print_number_of_poisoned_images:
      print(f"Total samples processed: {total_samples_processed}")
      print(f"Total poisoned samples: {total_poisoned_count}")

    return DataLoader(TensorDataset(torch.stack(poisoned_samples), torch.stack(poisoned_labels)), batch_size=batch_size, shuffle=True)

def create_backdoor_test_loader(test_loader, target_label=0, batch_size=4096):
    triggered_imgs, target_labels = [], []
    for images, labels in test_loader:
        mask = labels != target_label
        for img in images[mask]:
            triggered_imgs.append(trigger_single_image(img))
            target_labels.append(target_label)
    dataset = TensorDataset(torch.stack(triggered_imgs), torch.tensor(target_labels, dtype=torch.long))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

def scale_model(global_model_state_dict, local_state_dict, scaling_factor):
    result = {}
    for name, global_val in global_model_state_dict.items():
        if 'num_batches_tracked' in name:
            result[name] = local_state_dict[name].clone()
        else:
            update = local_state_dict[name] - global_val
            result[name] = global_val + (scaling_factor * update)
    return result

def sign_flip_attack(local_state_dict, scale=1.0):
    poisoned_dict = {}
    for name, val in local_state_dict.items():
        if 'num_batches_tracked' in name:
            poisoned_dict[name] = val.clone()
        else:
            poisoned_dict[name] = -scale * val.clone()
    return poisoned_dict


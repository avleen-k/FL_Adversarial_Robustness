import torch
import numpy as np
import random
from torchvision import datasets, transforms
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
from torch.nn.functional import cross_entropy
import time
import math

SEED = 1
TRAINING_BATCH_SIZE = 256
TEST_BATCH_SIZE = 4096
COMPUTATION_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def seed_random_generators(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)

def load_cifar10(data_dir="./data", test_batch_size=TEST_BATCH_SIZE):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False)

    samples_by_labels = {i: [] for i in range(10)}
    all_samples = []
    for img, label in train_set:
        samples_by_labels[label].append(img)
        all_samples.append((label, img))
    return samples_by_labels, all_samples, test_loader



def create_datasets(n_datasets, dataset_size, iid_rate, samples_by_labels, all_samples, batch_size=TRAINING_BATCH_SIZE):
    assert 0 <= iid_rate <= 1
    seed_random_generators()
    client_datasets = []
    n_iid_samples = int(np.round(dataset_size * iid_rate))
    n_main_label_samples = dataset_size - n_iid_samples
    main_labels = np.random.choice(list(range(10)), size=n_datasets, replace=n_datasets > 10)
    for main_label in main_labels:
        main_label_sample_indices = np.random.choice(len(samples_by_labels[main_label]), size=n_main_label_samples, replace=False)
        iid_label_sample_indices = np.random.choice(len(all_samples), size=n_iid_samples, replace=False)
        main_label_tensor = main_label * torch.ones(n_main_label_samples)
        images_of_client = [samples_by_labels[main_label][i] for i in main_label_sample_indices]
        iid_labels = [all_samples[i][0] for i in iid_label_sample_indices]
        images_of_client += [all_samples[i][1] for i in iid_label_sample_indices]
        if iid_rate == 0:
            labels_of_client = main_label_tensor
        elif iid_rate == 1:
            labels_of_client = torch.LongTensor(iid_labels)
        else:
            labels_of_client = torch.concat((main_label_tensor, torch.tensor(iid_labels)))
        client_datasets.append((torch.stack(images_of_client), labels_of_client.long()))
    
    return [DataLoader(TensorDataset(*client_dataset), batch_size=batch_size, shuffle=True) for client_dataset in client_datasets]

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 20, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.bn1 = nn.BatchNorm2d(20)
        self.dropout = nn.Dropout(p=0.25)
        self.conv2 = nn.Conv2d(20, 50, 5)
        self.bn2 = nn.BatchNorm2d(50)
        self.fc1 = nn.Linear(50 * 5 * 5, 512)
        self.bn3 = nn.BatchNorm1d(512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.bn1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.pool(F.relu(x))
        x = self.dropout(x)
        x = x.view(x.shape[0], 50 * 5 * 5)
        x = self.fc1(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def train_client(global_model_state_dict, local_dataset, test_dataloader=None,local_epochs=10, test_every_epoch=True, verbose=True, lr=0.01):
    """
    :param global model: CNN holding the parameters of the current global model
    :param local_dataset dataset of this client for training
    :param local_epochs number of local epochs
    :return state_dict containing the parameters of the trained model
    """
    if test_dataloader is not None and (test_every_epoch or internal_epoch == local_epochs - 1):
        local_model = CNN().to(COMPUTATION_DEVICE)
        local_model.load_state_dict(global_model_state_dict)
        optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, momentum=0.9, weight_decay=0.005)
        local_model.train()
        final_total_samples = None
        for internal_epoch in range(local_epochs):
            total_samples = 0
            epoch_loss = torch.zeros(1)
            start_time = time.time()
            correct = 0
            for batch_id, batch in enumerate(local_dataset):
                optimizer.zero_grad()
                data, targets = batch
                targets = targets.to(COMPUTATION_DEVICE)
                total_samples += targets.shape[0]
                output = local_model(data.to(COMPUTATION_DEVICE))
                predicted_classes = torch.argmax(output, dim=1)
                correct += torch.eq(predicted_classes, targets).sum().cpu().item()
                loss = cross_entropy(output,targets)
                loss.backward()

                optimizer.step()
                epoch_loss += loss.detach().cpu()
            train_acc = correct/total_samples

            elapsed = time.time() - start_time
            epoch_loss = float(epoch_loss) / total_samples
            if test_every_epoch or internal_epoch == local_epochs - 1:
                test_loss, test_acc = test_model(local_model, test_dataloader, COMPUTATION_DEVICE)
            else:
                test_loss, test_acc = -1, -1

            if verbose or internal_epoch == local_epochs - 1:
                print(f'\tepoch {internal_epoch:3d} | duration: {elapsed:1.5f} '
                    f'| loss {epoch_loss:5.2f} '
                    f'| ppl {math.exp(epoch_loss) if epoch_loss < 30 else -1.:8.2f}'
                    f'| train_acc = {train_acc:1.5f} | acc={test_acc:1.5f}')
            start_time = time.time()
            if final_total_samples is None:
                final_total_samples = total_samples
            assert final_total_samples == total_samples
        return {name: data.cpu() for name, data in local_model.state_dict().items()}

def test_model(model, dataloader, computation_device, print_acc=False):
    
    predictions = []
    correct = []
    loss_values = []
    model.eval()
    total_samples = 0
    for batch_id, batch in enumerate(dataloader):
        data, targets = batch
        total_samples += targets.shape[0]
        output = model(data.to(computation_device)).detach()
        targets = targets.to(computation_device)
        loss = cross_entropy(output, targets).detach().cpu()
        loss_values += targets.shape[0] * [loss]
        predictions.append(output)
        correct.append(targets)
    correct = torch.cat(correct)
    predictions = torch.cat(predictions)
    predictions = torch.argmax(predictions, dim=1)
    correct = torch.eq(predictions, correct).sum()
    loss = torch.mean(torch.stack(loss_values)).item()
    acc = (correct/total_samples).cpu().item()
    if print_acc:
        print(f'Accuracy: {acc}')
    model.train()
    return loss, acc
import os
import sys
import json
import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from torch.utils.data import WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score, roc_curve, auc
import pandas as pd
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    data_path = r"xxxx"
    assert os.path.exists(data_path), "{} path does not exist.".format(data_path)

    data_transform = {
        "train": transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.RandomRotation(15)], p=0.5),
            transforms.RandomApply([transforms.ColorJitter(
                brightness=0.2, contrast=0.2,
                saturation=0.2, hue=0.2)], p=0.5),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        "val": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

    train_dataset = datasets.ImageFolder(root=os.path.join(data_path, "train_data"), transform=data_transform["train"])
    validate_dataset = datasets.ImageFolder(root=os.path.join(data_path, "val_data"), transform=data_transform["val"])
    train_num = len(train_dataset)
    val_num = len(validate_dataset)

    flower_list = train_dataset.class_to_idx
    cla_dict = dict((val, key) for key, val in flower_list.items())
    json_str = json.dumps(cla_dict, indent=4)
    with open(os.path.join(data_path, 'class_indices.json'), 'w') as json_file:
        json_file.write(json_str)

    targets = np.array([s[1] for s in train_dataset.samples])

    class_weights = compute_class_weight('balanced', classes=np.unique(targets), y=targets)
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    image_height, image_width = 224, 224
    channels = 3
    features = np.array([train_dataset[i][0].view(channels, image_height, image_width).numpy()
                         for i in range(len(train_dataset))])
    labels = targets
    features_reshaped = features.reshape(len(features), -1)
    smote = SMOTE(random_state=42)
    features_resampled, labels_resampled = smote.fit_resample(features_reshaped, labels)
    features_resampled = features_resampled.reshape(-1, channels, image_height, image_width)
    resampled_dataset = torch.utils.data.TensorDataset(
        torch.tensor(features_resampled, dtype=torch.float32),
        torch.tensor(labels_resampled, dtype=torch.long)
    )

    batch_size = 64
    train_loader = torch.utils.data.DataLoader(resampled_dataset, batch_size=batch_size, shuffle=True)
    validate_loader = torch.utils.data.DataLoader(validate_dataset, batch_size=4, shuffle=False)
    print("using {} images for training, {} images for validation.".format(len(resampled_dataset), val_num))

    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    num_ftrs = net.fc.in_features
    net.fc = nn.Linear(num_ftrs, 2)
    net.to(device)

    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.SGD(net.parameters(), lr=0.0002, momentum=0.9, weight_decay=1e-4)
    epochs = 70
    save_path = os.path.abspath(os.path.join(os.getcwd(), 'xxxx'))
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    best_acc = 0.0
    best_auc = 0.0
    columns = ['Sample_ID', 'gt_class', 'pred_class', 'probs_class_0', 'probs_class_1']

    early_stop_patience = 10
    early_stop_counter = 0
    best_val_loss = float('inf')

    def plot_and_save_roc(train_fpr, train_tpr, train_auc, val_fpr, val_tpr, val_auc, filename):
        plt.figure(figsize=(10, 8))
        plt.plot(train_fpr, train_tpr, label=f'Training (AUC = {train_auc:.3f})', color='blue', linewidth=2)
        plt.plot(val_fpr, val_tpr, label=f'Validation (AUC = {val_auc:.3f})', color='red', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Depth Invasion Prediction ROC Curve')
        plt.legend(loc='lower right')
        plt.grid(True)
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'ROC curve saved to {filename}')

    train_auc_list = []
    val_auc_list = []

    for epoch in range(epochs):
        net.train()
        acc_num = torch.zeros(1).to(device)
        sample_num = 0
        y_true_train = []
        y_score_train = []
        train_results = []
        train_loss_total = 0.0

        train_bar = tqdm(train_loader, file=sys.stdout, ncols=100)
        for batch_idx, data in enumerate(train_bar):
            images, labels = data
            sample_num += images.shape[0]

            outputs = net(images.to(device))
            probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()
            pred_classes = torch.max(outputs, dim=1)[1].cpu().numpy()

            y_true_train.extend(labels.numpy())
            y_score_train.extend(probs[:, 1])

            for i in range(len(images)):
                sample_id = f"batch_{batch_idx}_sample_{i}"
                train_results.append([
                    sample_id,
                    labels[i].item(),
                    pred_classes[i],
                    probs[i][0],
                    probs[i][1]
                ])

            optimizer.zero_grad()
            loss = loss_function(outputs, labels.to(device))
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()
            pred_class = torch.max(outputs, dim=1)[1]
            acc_num += torch.eq(pred_class, labels.to(device)).sum()
            train_acc = acc_num.item() / sample_num
            train_bar.desc = f"train epoch[{epoch+1}/{epochs}] loss:{loss:.3f} acc:{train_acc:.3f}"

        try:
            train_auc = roc_auc_score(y_true_train, y_score_train)
            train_fpr, train_tpr, _ = roc_curve(y_true_train, y_score_train)
            train_auc_list.append(train_auc)
        except ValueError:
            train_auc = 0.5
            train_fpr, train_tpr = [0, 1], [0, 1]
            train_auc_list.append(0.5)

        net.eval()
        acc_num = 0.0
        y_true_val = []
        y_score_val = []
        val_results = []
        val_loss_total = 0.0

        with torch.no_grad():
            for batch_idx, val_data in enumerate(validate_loader):
                val_images, val_labels = val_data
                outputs = net(val_images.to(device))
                probs = torch.softmax(outputs, dim=1).detach().cpu().numpy()
                pred_classes = torch.max(outputs, dim=1)[1].cpu().numpy()

                y_true_val.extend(val_labels.numpy())
                y_score_val.extend(probs[:, 1])

                val_loss = loss_function(outputs, val_labels.to(device))
                val_loss_total += val_loss.item()

                for i in range(len(val_images)):
                    if batch_idx * 4 + i < len(validate_dataset.samples):
                        img_path = validate_dataset.samples[batch_idx * 4 + i][0]
                        img_name = os.path.basename(img_path)
                    else:
                        img_name = f"val_batch_{batch_idx}_sample_{i}"
                    val_results.append([
                        img_name,
                        val_labels[i].item(),
                        pred_classes[i],
                        probs[i][0],
                        probs[i][1]
                    ])

                predict_y = torch.max(outputs, dim=1)[1]
                acc_num += torch.eq(predict_y, val_labels.to(device)).sum().item()

        val_acc = acc_num / val_num
        avg_val_loss = val_loss_total / len(validate_loader)

        try:
            val_auc = roc_auc_score(y_true_val, y_score_val)
            val_fpr, val_tpr, _ = roc_curve(y_true_val, y_score_val)
            val_auc_list.append(val_auc)
        except ValueError:
            val_auc = 0.5
            val_fpr, val_tpr = [0, 1], [0, 1]
            val_auc_list.append(0.5)

        print(f'[epoch {epoch+1}] train_acc: {train_acc:.3f}  train_auc: {train_auc:.3f} | '
              f'val_acc: {val_acc:.3f}  val_auc: {val_auc:.3f}  val_loss: {avg_val_loss:.4f}')

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(net.state_dict(), os.path.join(save_path, 'best_auc_model.pth'))
            print(f'  --> Best AUC model saved (AUC={best_auc:.4f})')
            plot_and_save_roc(train_fpr, train_tpr, train_auc,
                              val_fpr, val_tpr, val_auc,
                              os.path.join(save_path, 'best_roc_curve.png'))
            pd.DataFrame(train_results, columns=columns).to_csv(
                os.path.join(save_path, 'best_train_results.csv'), index=False)
            pd.DataFrame(val_results, columns=columns).to_csv(
                os.path.join(save_path, 'best_val_results.csv'), index=False)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            print(f'  Early stopping counter: {early_stop_counter}/{early_stop_patience}')
            if early_stop_counter >= early_stop_patience:
                print(f'Early stopping triggered at epoch {epoch+1}')
                break

    print(f'\nTraining complete. Best Val AUC: {best_auc:.4f}')

if __name__ == '__main__':
    main()

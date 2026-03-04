import os
import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
import numpy as np
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using {} device.".format(device))

    # 数据路径设置
    data_path = r"D:\Anaconda\envs\pytorch\code_four-main\dataset_gene"
    assert os.path.exists(data_path), f"{data_path} does not exist."
    
    # 修改数据预处理（移除随机增强）
    data_transform = {
        "train": transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # 使用ImageNet标准归一化
        ]),
        "val": transforms.Compose([
            transforms.Resize(224),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

    # 加载数据集
    train_dataset = datasets.ImageFolder(root=os.path.join(data_path, "train_data"), 
                                        transform=data_transform["train"])
    val_dataset = datasets.ImageFolder(root=os.path.join(data_path, "val_data"), 
                                      transform=data_transform["val"])
    
    # 创建数据加载器
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # ========== 修改ResNet-50模型 ==========
    # 加载预训练模型并移除全连接层
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model = nn.Sequential(*list(model.children())[:-1])  # 移除fc层
    
    # 冻结所有层
    for param in model.parameters():
        param.requires_grad = False
    
    model = model.to(device)
    model.eval()  # 设置为评估模式
    print("Model ready. Output feature dim:", 2048)  # ResNet-50 avgpool输出2048维

    # ========== 特征提取函数 ==========
    def extract_features(loader, save_name):
        features = []
        labels = []
        filenames = []
        
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(loader):
                # 前向传播
                outputs = model(inputs.to(device))
                outputs = outputs.squeeze()  # 从 [batch, 2048, 1, 1] 转为 [batch, 2048]
                
                # 收集数据
                features.append(outputs.cpu().numpy())
                labels.extend(targets.numpy())
                
                # 获取文件名
                start_idx = batch_idx * batch_size
                end_idx = start_idx + len(inputs)
                batch_filenames = [loader.dataset.samples[i][0].split(os.sep)[-1] 
                                  for i in range(start_idx, end_idx)]
                filenames.extend(batch_filenames)
                
                print(f"Processed batch {batch_idx+1}/{len(loader)}")

        # 合并并保存
        features = np.concatenate(features, axis=0)
        labels = np.array(labels)
        filenames = np.array(filenames)
        
        np.save(f"{save_name}_features.npy", features)
        np.save(f"{save_name}_labels.npy", labels)
        np.save(f"{save_name}_filenames.npy", filenames)
        print(f"Saved {save_name} features: {features.shape}")
        
        return features

    # ========== 提取特征 ==========
    print("\nExtracting training features...")
    train_features = extract_features(train_loader, "train")
    
    print("\nExtracting validation features...")
    val_features = extract_features(val_loader, "val")

    # ========== PCA降维 ==========
    print("\nApplying PCA...")
    pca = PCA(n_components=32)
    
    # 在训练集上拟合PCA
    train_features_pca = pca.fit_transform(train_features)
    
    # 转换验证集
    val_features_pca = pca.transform(val_features)
    
    # 保存降维结果
    np.save("train_features_pca32.npy", train_features_pca)
    np.save("val_features_pca32.npy", val_features_pca)
    print("PCA explained variance ratio:", pca.explained_variance_ratio_.sum())  # 应 >0.8
    
    # 保存PCA模型（可选）
    # import joblib
    # joblib.dump(pca, "pca_model.pkl")
    
    # print("All done! PCA-reduced features saved.")

if __name__ == '__main__':
    main()
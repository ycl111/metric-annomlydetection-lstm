import time

import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn
import os
import pandas as pd
import numpy as np

from model import *

scaler = StandardScaler()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def read_data(datadir, window_size=90):
    filenames = os.listdir(datadir)
    count = 0
    train_data = []
    test_data = []
    for file in filenames:
        if file.endswith(".csv"):
            data = pd.read_csv(os.path.join(datadir, file))
            # nan替换为0
            data["value"] = data["value"].fillna(0)
            data = data.values
            # 归一化
            if count == 0:
                scaler.fit(data[:, 1:-1])
            data[:, 1:-1] = scaler.transform(data[:, 1:-1])
            train_length = int((len(data) - window_size) * 0.5)
            for i in range(len(data) - window_size):
                # 0.5为训练集 0.5为测试集
                if i <= train_length:
                    train_data.append(data[i:i + window_size, :])
                else:
                    test_data.append(data[i:i + window_size, :])
    train_data = np.stack(train_data)
    test_data = np.stack(test_data)
    return train_data, test_data


def batch_data(data, batchsize=64):
    batch_all = []
    for i in range(len(data) // batchsize):
        batch_all.append(data[i * batchsize:(i + 1) * batchsize, :, :])
    if len(data) % batchsize != 0:
        batch_all.append(data[len(data) - len(data) % batchsize:, :, :])
    return batch_all


def train_model(train_batch, test_Batch, duration=7):
    lstmmodel = LSTMModel()
    lstmmodel.to(device)
    fn_loss = nn.MSELoss()
    fn_loss.to(device)
    lr = 0.01
    optimizer = torch.optim.Adam(params=lstmmodel.parameters(), lr=lr)
    epoch = 10
    total_train_step = 0
    starttime = time.time()
    for step in range(epoch):
        print("第{}轮训练开始：\n".format(step + 1))
        # 开始训练
        lstmmodel.train()
        for X in train_batch:
            train_target_label = X[:, :, 2]

            # 如果是异常数据 那么从列表中减去此样本
            iloc_list = []
            for i in range(len(train_target_label)):
                if 1 in train_target_label[i].tolist():
                    iloc_list.append(i)
            if len(iloc_list) != 0:
                X = np.delete(X, iloc_list, axis=0)
                # 如果删减之后 列表为空 那么继续下一次循环
                if len(X) == 0:
                    continue
            train_feature_value = X[:, :-1, 1:-1]
            train_feature_value = torch.tensor(train_feature_value.tolist()).to(device)
            train_target_value = X[:, -1, 1:-1]
            train_target_value = torch.tensor(train_target_value.tolist()).to(device)
            predict_value = lstmmodel(train_feature_value)
            loss = fn_loss(predict_value, train_target_value)
            total_train_step += 1
            if total_train_step % 10 == 0:
                endtime = time.time()
                print(endtime - starttime)
                print("训练{}次，损失为{}\n".format(total_train_step, loss.item()))
        # 验证 根据当前值是否再预测值阈值范围 查找异常值 与实际进行对比 计算出查准率 查全率 f1
        with torch.no_grad():
            lstmmodel.eval()
            predict_label_all = []
            test_target_label_all = []
            for X in test_Batch:
                test_feature_value = X[:, :-1, 1:-1]
                test_feature_value = torch.tensor(test_feature_value.tolist()).to(device)
                test_target_value = X[:, -1, 1:-1]
                test_target_value = torch.tensor(test_target_value.tolist()).to(device)
                test_target_label = X[:, -1, 2]

                predict_value = lstmmodel(test_feature_value)
                # 反归一化
                predict_value = scaler.inverse_transform(predict_value)
                test_target_value = scaler.inverse_transform(test_target_value)
                # 如果误差在阈值以上 那么表示为异常数据
                predict_label_single = []
                for i in range(len(X)):
                    if (test_target_value[i,0] < (predict_value[i,0] * 0.95)):
                        predict_label = 1
                    else:
                        predict_label = 0
                    predict_label_single.append(predict_label)
                predict_label_all.append(np.array(predict_label_single))
                test_target_label_all.append(test_target_label)
            predict_label_all = np.concatenate(predict_label_all)
            test_target_label_all = np.concatenate(test_target_label_all)
            # 当预测值出现在实际的一个周期内异常点时 那么预测值在一个周期内都置为1
            slice_idx = []  # 当前后数值不同 记录索引点
            for i in range(len(test_target_label_all)):
                if (i > 1) and (test_target_label_all[i] != test_target_label_all[i - 1]):
                    slice_idx.append(i)
            # annormal标志位 记录是否是异常点
            if test_target_label_all[0] == 0:
                annormal = False
            else:
                annormal = True
            pos = 0
            for sp in slice_idx:
                if annormal:
                    if 1 in predict_label_all[pos:min(pos + duration, sp)].tolist():
                        predict_label_all[pos:min(pos + duration, sp)] = 1
                annormal = not annormal
                pos = sp
            # 如果最后到末尾都是异常点 需要再处理一次
            if annormal:
                if 1 in predict_label_all[pos:]:
                    predict_label_all[pos:] = 1
            # 模型评估结果
            print("第{}轮模型异常检测评估结果：".format(step + 1))
            accuracy = accuracy_score(test_target_label_all, predict_label_all)
            print("精确率为：{}".format(accuracy))
            precision = precision_score(test_target_label_all, predict_label_all)
            print("查准率为:{}".format(precision))
            recall = recall_score(test_target_label_all, predict_label_all)
            print("查全率为：{}".format(recall))
            f1 = f1_score(test_target_label_all, predict_label_all)
            print("F1-Score为：{}".format(f1))


if __name__ == '__main__':
    datadir = "data/linear_data"
    train_data, test_data = read_data(datadir)
    train_batch = batch_data(train_data)
    test_batch = batch_data(test_data)
    train_model(train_batch, test_batch)

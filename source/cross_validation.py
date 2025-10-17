## 기본 라이브러리 설치
import sys, pickle, os
import math, json, time
import decimal
import matplotlib.pyplot as plt
import matplotlib.mlab as mlab
import numpy as np
import random as rn
import pandas as pd
import statistics
import warnings

# sklearn의 모든 경고 숨기기
warnings.filterwarnings("ignore", message=".*only one class is present in y_true.*")
warnings.filterwarnings("ignore", message=".*ROC AUC score is not defined.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
from sklearn.exceptions import UndefinedMetricWarning
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim import lr_scheduler

# 데이터 병렬 처리 GPU용
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from random import shuffle
from copy import deepcopy
from itertools import product
from arguments import argparser, logging
from sklearn.metrics import roc_auc_score as auc_score
from sklearn.preprocessing import MinMaxScaler

from heterogeneous_data import *


np.random.seed(1)
rn.seed(1)

TABSY = "\t"

# ## 체크포인트 저장하기
# def save_checkpoint(data, checkpoint_name):
#     with open(f'checkpoint_{checkpoint_name}.pkl', 'wb') as f:
#         pickle.dump(data, f)
#     print(f"Checkpoint saved: {checkpoint_name}")

# ## 체크포인트 로딩
# def load_checkpoint(checkpoint_name):
#     if os.path.exists(f'checkpoint_{checkpoint_name}.pkl'):
#         with open(f'checkpoint_{checkpoint_name}.pkl', 'rb') as f:
#             return pickle.load(f)
#     return None

def setup(rank, world_size):
    """분산 병렬 처리(DDP)를 위한 초기 설정 담당"""
    os.environ['MASTER_ADDR'] = '127.0.0.1'  # localhost로 변경
    os.environ['MASTER_PORT'] = '12345'      # 일반 사용자 포트로 변경
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    """DDP 정리"""
    dist.destroy_process_group()

## CUDA 디바이스 사용 설정하기
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

## 메인 목표인 DTI 예측 모델에 대한 클래스
class EarlyStopping:
    """val_loss가 15회 이상 개선이 안 되면 학습을 조기 종료 시킨다!!"""
    def __init__(self, patience=15, verbose=False, fold_info=0, epoch_info=0, log_info='empty', delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.fold_info = fold_info
        self.epoch_info = epoch_info
        self.log_info = log_info

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            ## 첫 호출
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
        elif score < self.best_score + self.delta:
            ## val_loss가 개선이 안 될때: 새로운 val_loss가 이전 최소값보다 delta만큼 충분히 낮아지지 않았다
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            ## val_loss가 개선이 된 경우
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, fold_info, epoch_info, log_info):
        ## 체크포인트 저장: 최적의 val_loss를 달성할 때마다 모델의 상태를 저장한다
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        save_path = os.path.join(log_info, f'dti_{fold_info}_{epoch_info}_checkpoint.pt')
        torch.save(model.state_dict(), save_path)
        self.val_loss_min = val_loss

def loadDataset_dti(X, Y, Xall, Yall, labels, batch_size):
    """DTI 예측 모델의 train, valid, test 데이터셋을 미니 배치로 분할 후, 약물 및 단백질 특징 벡터를 통합 후 모델의 입력 형태에 맞게 준비"""
    # X: 약물 특징 벡터, Y: 단백질 특징 벡터, Xall: 약물 확장 특징, Yall: 단백질 확장 특징
    # labels: 상호작용 레이블(0 or 1), batch_size: 미니 배치 크기(한 번에 모델에 전달할 데이터 쌍 개수)
    x_len = len(X)
    y_len = len(Y)

    ## 데이터셋 크기가 배치 크기보다 작은 경우 (단일 배치로 처리)
    if(x_len < batch_size):
        data_all = np.concatenate((X, Xall, Y, Yall), 1)    # 네 가지 특징 벡터를 수평 방향으로 결합
        # data_all = np.concatenate((X, Y, Xall, Yall), 1)    # 네 가지 특징 벡터를 수평 방향으로 결합
        data_all = [data_all]
        data_label = [labels]
        one_count = labels.count(1)
        batch_len=1
    else:
        ## 데이터셋 크기가 배치 크기보다 큰 경우는 다중 배치로 분할!!
        batch_len = math.floor(x_len/batch_size)        ## 우선 배치 크기가 맞는 배치만 먼저 처리

        ## 무결성 검사: 약물 데이터 길이랑, 단백질 데이터 길이가 일치하는지 확인
        if(x_len == y_len):
            data_all = []       ## 입력 데이터
            data_label = []     ## 정답 레이블 (0 or 1)
            one_count = []
            idx = 0
            ## 완전한 배치 처리
            for i in range(batch_len):
                tmp_idx = idx+batch_size
                tmp_x = X[idx:tmp_idx]
                tmp_xall = Xall[idx:tmp_idx]
                tmp_y = Y[idx:tmp_idx]
                tmp_yall = Yall[idx:tmp_idx]
                tmp = np.concatenate((tmp_x, tmp_xall, tmp_y, tmp_yall), axis=1)
                # tmp = np.concatenate((tmp_x, tmp_y, tmp_xall, tmp_yall), axis=1)
                data_all.append(tmp)

                tmp_label = labels[idx:tmp_idx]
                tmp_count = tmp_label.count(1)
                one_count.extend([tmp_count])
                data_label.append(tmp_label)
                idx = idx+batch_size
            ## 남은 불완전한 배치 처리하기
            if idx < x_len:
                tmp_x = X[idx:x_len]
                tmp_xall = Xall[idx:x_len]
                tmp_y = Y[idx:x_len]
                tmp_yall = Yall[idx:x_len]
                tmp = np.concatenate((tmp_x, tmp_xall, tmp_y, tmp_yall), axis=1)
                data_all.append(tmp)

                tmp_label = labels[idx:x_len]
                tmp_count = tmp_label.count(1)
                one_count.extend([tmp_count])
                data_label.append(tmp_label)
                
                # 배치 개수 1개 추가
                batch_len += 1 

        else:
            print("length error!")

    return data_all, data_label, batch_len, one_count

# def loadDataset_dti(X, Y, Xall, Yall, labels, batch_size):
#     """DTI 예측 모델의 train, valid, test 데이터셋을 미니 배치로 분할"""
    
#     # 🔥 수정: labels 처리 방식 개선
#     print(f"🔍 loadDataset_dti input check:")
#     print(f"  labels type: {type(labels)}")
#     print(f"  labels sample: {labels[:3] if len(labels) > 3 else labels}")
    
#     # labels를 평탄화 (flatten) - 중첩 리스트를 단일 리스트로 변환
#     if len(labels) > 0 and isinstance(labels[0], list):
#         # [[1], [0], [1]] → [1, 0, 1] 로 변환
#         flat_labels = [item[0] if isinstance(item, list) else item for item in labels]
#     else:
#         # 이미 평탄한 리스트인 경우 그대로 사용
#         flat_labels = labels
    
#     labels = flat_labels  # 이제 labels는 [1, 0, 1, ...] 형태
    
#     x_len = len(X)
#     y_len = len(Y)

#     ## 데이터셋 크기가 배치 크기보다 작은 경우
#     if x_len < batch_size:
#         data_all = np.concatenate((X, Xall, Y, Yall), axis=1)
#         data_all = [data_all]
#         data_label = [labels]  # 전체 레이블을 하나의 배치로
#         one_count = labels.count(1)  # 이제 정상 작동
#         batch_len = 1
#     else:
#         ## 다중 배치 처리
#         batch_len = math.floor(x_len / batch_size)

#         if x_len == y_len:
#             data_all = []
#             data_label = []
#             one_count = []
#             idx = 0
            
#             ## 완전한 배치 처리
#             for i in range(batch_len):
#                 tmp_idx = idx + batch_size
#                 tmp_x = X[idx:tmp_idx]
#                 tmp_xall = Xall[idx:tmp_idx]
#                 tmp_y = Y[idx:tmp_idx]
#                 tmp_yall = Yall[idx:tmp_idx]
#                 tmp = np.concatenate((tmp_x, tmp_xall, tmp_y, tmp_yall), axis=1)
#                 data_all.append(tmp)

#                 tmp_label = labels[idx:tmp_idx]  # 이제 평탄한 리스트에서 슬라이싱
#                 tmp_count = tmp_label.count(1)   # 정상 작동
#                 one_count.append(tmp_count)
#                 data_label.append(tmp_label)
#                 idx = idx + batch_size
                
#             ## 남은 불완전한 배치 처리
#             if idx < x_len:
#                 tmp_x = X[idx:x_len]
#                 tmp_xall = Xall[idx:x_len]
#                 tmp_y = Y[idx:x_len]
#                 tmp_yall = Yall[idx:x_len]
#                 tmp = np.concatenate((tmp_x, tmp_xall, tmp_y, tmp_yall), axis=1)
#                 data_all.append(tmp)

#                 tmp_label = labels[idx:x_len]
#                 tmp_count = tmp_label.count(1)
#                 one_count.append(tmp_count)
#                 data_label.append(tmp_label)
                
#                 batch_len += 1
#         else:
#             print("length error!")

#     return data_all, data_label, batch_len, one_count

class dta_model(nn.Module):
    """HIDTI의 메인 task인 DTI를 예측하는 메인 모델!!"""
    def __init__(self, NUM_FILTERS, FILTER_LENGTH2, input_dim):
        super(dta_model, self).__init__()
        self.relu = nn.ReLU()
        self.leakyReLU = torch.nn.LeakyReLU()
        self.maxpool = nn.AdaptiveMaxPool1d(1)
        self.drop = nn.Dropout(p=0.5)
        #dvec=300, ddi:707, dse:4192, ddis:5603 = 6711
        #pvec=100, ppi:1489, psim:1489, pdis:5603 = 8681

        ## 특징 변환 layer
        self.layer1 = torch.nn.Sequential(
            nn.Linear(input_dim, int(input_dim/2)),
            nn.LayerNorm(int(input_dim/2)),
            nn.ReLU(),
            nn.Linear(int(input_dim/2),int(input_dim/8)),
            )

        ## 잔차 연결
        self.projection1 = torch.nn.Sequential(
            nn.Linear(input_dim,int(input_dim/8))
            )
        
        ## 최종 출력 layer
        self.out = torch.nn.Sequential(
            nn.LayerNorm(int(input_dim/8)),
            nn.ReLU(),
            nn.Linear(int(input_dim/8), int(input_dim/32)),
            nn.LayerNorm(int(input_dim/32)),
            nn.ReLU(),
            nn.Linear(int(input_dim/32), 1),
            )

    # def forward(self, dr1, dr3, dr4, pr1, pr2, pr3, pr4):
    #     """이종 정보의 통합 및 예측"""
    #     concat = torch.cat([dr1, dr3, dr4, pr1, pr2, pr3, pr4], dim=1)      ## 모든 약물 및 단백질 이종 정보를 concat 시킨다

    #     x1 = self.layer1(concat)
    #     x1 += self.projection1(concat)

    #     predictions = self.out(x1)

    #     return torch.sigmoid(predictions)  

    def forward(self, x):
        """이종 정보의 통합 및 예측"""
        # 입력 벡터 x를 각 특징에 맞게 슬라이싱합니다.
        # loadDataset_dti에서 X, Xall, Y, Yall 순으로 concat하므로 그에 맞춰 슬라이싱
        
        # 약물 기본 특징 (X)
        dr1 = x[:, 0:300]           # drug mol2vec (300차원)
        
        # 약물 확장 특징 (Xall)
        # dvec=300, ddi:707, dse:4192, ddis:5603 = 10602
        idx = 300
        dr_ddi = x[:, idx:idx+707]      # DDI (707차원)
        idx += 707
        dr_dse = x[:, idx:idx+4192]     # DSE (4192차원)  
        idx += 4192
        dr_dis = x[:, idx:idx+5603]     # DIS (5603차원)
        idx += 5603
        
        # 단백질 기본 특징 (Y)
        pr1 = x[:, idx:idx+100]         # protein protvec (100차원)
        idx += 100
        
        # 단백질 확장 특징 (Yall)
        # pvec=100, ppi:1489, psim:1489, pdis:5603 = 8681
        pr_ppi = x[:, idx:idx+1489]     # PPI (1489차원)
        idx += 1489
        pr_psim = x[:, idx:idx+1489]    # PSIM (1489차원)
        idx += 1489
        pr_pdis = x[:, idx:idx+5603]    # PDIS (5603차원)

        # 원본 forward 함수의 인자 순서에 맞춰 결합
        # def forward(self, dr1, dr3, dr4, pr1, pr2, pr3, pr4):
        # dr3 -> ddi+dse, dr4 -> dis
        # pr2 -> ppi, pr3 -> psim, pr4 -> pdis
        dr3 = torch.cat([dr_ddi, dr_dse], dim=1)
        dr4 = dr_dis
        pr2 = pr_ppi
        pr3 = pr_psim
        pr4 = pr_pdis

        concat = torch.cat([dr1, dr3, dr4, pr1, pr2, pr3, pr4], dim=1)

        x1 = self.layer1(concat)
        x1 += self.projection1(concat)

        predictions = self.out(x1)

        return torch.sigmoid(predictions) 
    

## DDI(약물-약물 상호작용) 예측 모델에 대한 클래스
class EarlyStopping_ddi:
    def __init__(self, patience=15, verbose=False, fold_info=0, epoch_info=0, log_info='empty', delta=0):
        
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.fold_info = fold_info
        self.epoch_info = epoch_info
        self.log_info = log_info

    def __call__(self, val_loss, model):

        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, fold_info, epoch_info, log_info):
        
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        save_path = os.path.join(log_info, f'ddi_{fold_info}_{epoch_info}_checkpoint.pt')
        torch.save(model.state_dict(), save_path)
        self.val_loss_min = val_loss

def loadDataset_ddi(X, labels, batch_size):
    """입력 특징 벡터와 레이블을 받아서 미니 배치로 나눈다(약물 표적이 아닌 약물 하나를 단위로 사용하므로, 단백질 관련 입력(Y, Yall)을 받지 않음)"""
    x_len = len(X)

    if(x_len<batch_size):
        data_one = [X]
        data_label = [labels]
        batch_len=1
    else:
        batch_len = math.floor(x_len/batch_size)

        data_one = []
        data_label = []
        idx = 0
        for i in range(batch_len):
            tmp_idx = idx+batch_size
            tmp_x = X[idx:tmp_idx]
            data_one.append(tmp_x)
                
            tmp_label = labels[idx:tmp_idx]
            data_label.append(tmp_label)
            idx = idx+batch_size
    
    return data_one, data_label, batch_len

class drugint_model(nn.Module):
    """Drug-Drug Interaction 모델"""
    def __init__(self, DVEC_SIZE):
        super(drugint_model, self).__init__()
        self.relu = nn.ReLU()
        self.maxpool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Linear(DVEC_SIZE, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 128)
        self.out = nn.Linear(128, 707)      ## 707개의 다른 약물 각각과 현재 약물의 상호 작용 반환

        self.drop = nn.Dropout(p=0.1)

    def forward(self,x):
        encode_smiles = x

        FC1 = self.relu(self.fc1(x))
        FC1 = self.drop(FC1)
        FC2 = self.relu(self.fc2(FC1))
        FC2 = self.drop(FC2)
        FC3 = self.relu(self.fc3(FC2))
        FC3 = self.drop(FC3)
        predictions = self.out(FC3)

        return torch.sigmoid(predictions)

## DSIE 예측 모델에 대한 클래스
class EarlyStopping_dse:
    def __init__(self, patience=15, verbose=False, fold_info=0, epoch_info=0, log_info='empty', delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.fold_info = fold_info
        self.epoch_info = epoch_info
        self.log_info = log_info

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, fold_info, epoch_info, log_info):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        save_path = os.path.join(log_info, f'dse_{fold_info}_{epoch_info}_checkpoint.pt')
        torch.save(model.state_dict(), save_path)
        self.val_loss_min = val_loss

def loadDataset_dse(X, labels, batch_size):
    """입력 특징 벡터와 레이블을 받아서 미니 배치로 나눈다(약물 표적이 아닌 약물 하나를 단위로 사용하므로, 단백질 관련 입력(Y, Yall)을 받지 않음)"""
    x_len = len(X)

    if(x_len<batch_size):
        data_one = [X]
        data_label = [labels]
        batch_len=1
    else:
        batch_len = math.floor(x_len/batch_size)

        data_one = []
        data_label = []
        idx = 0
        for i in range(batch_len):
            tmp_idx = idx+batch_size
            tmp_x = X[idx:tmp_idx]
            data_one.append(tmp_x)
                
            tmp_label = labels[idx:tmp_idx]
            data_label.append(tmp_label)
            idx = idx+batch_size
    
    return data_one, data_label, batch_len

class side_model(nn.Module):
    """Drug-Side Effect(DSIE) 모델"""
    def __init__(self, DVEC_SIZE):
        super(side_model, self).__init__()
        self.relu = nn.ReLU()
        self.maxpool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Linear(DVEC_SIZE, 4096)
        self.fc2 = nn.Linear(4096, 2048)
        self.fc3 = nn.Linear(2048, 1024)
        self.out = nn.Linear(1024,4192)     ## 데이터셋 내 총 부작용 개수와 일치

        self.drop = nn.Dropout(p=0.1)

    def forward(self,x):
        encode_smiles = x

        FC1 = self.relu(self.fc1(x))
        FC1 = self.drop(FC1)
        FC2 = self.relu(self.fc2(FC1))
        FC2 = self.drop(FC2)
        FC3 = self.relu(self.fc3(FC2))
        FC3 = self.drop(FC3)
        predictions = self.out(FC3)

        return torch.sigmoid(predictions)

## DDIS 예측 모델에 대한 클래스
class EarlyStopping_dis:
    def __init__(self, patience=15, verbose=False, fold_info=0, epoch_info=0, log_info='empty', delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.fold_info = fold_info
        self.epoch_info = epoch_info
        self.log_info = log_info

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, fold_info, epoch_info, log_info):
        
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        save_path = os.path.join(log_info, f'dis_{fold_info}_{epoch_info}_checkpoint.pt')
        torch.save(model.state_dict(), save_path)
        self.val_loss_min = val_loss

def loadDataset_dis(X, labels, batch_size):
    """DDIS 예측 모델의 학습 데이터를 미니 배치 단위로 쪼갠다."""
    x_len = len(X)

    if(x_len < batch_size):
        """데이터 개수 < batch_size일 경우, 전체를 하나의 배치로!!"""
        data_one = [X]      
        data_label = [labels]       ## 각 데이터에 해당하는 정답 레이블
        batch_len=1        
    else:
        batch_len = math.floor(x_len/batch_size)

        data_one = []        ## 입력할 특징 데이터
        data_label = []      ## 각 데이터에 해당하는 정답 레이블
        idx = 0
        for i in range(batch_len):
            tmp_idx = idx+batch_size
            tmp_x = X[idx:tmp_idx]
            data_one.append(tmp_x)
                
            tmp_label = labels[idx:tmp_idx]
            data_label.append(tmp_label)
            idx = idx+batch_size

    return data_one, data_label, batch_len

class disease_model(nn.Module):
    """Drug-Disease Interaction(DDIS) 모델"""
    def __init__(self, DVEC_SIZE):
        super(disease_model, self).__init__()
        self.relu = nn.ReLU()
        self.maxpool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Linear(DVEC_SIZE, 1024)       ## 아래에서는 DVEC_SIZE를 1812로 입력받음 -> 모델은 1812차원의 벡터를 입력으로!!
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 128)
        self.out = nn.Linear(128, 5603)     ## 5603개의 다른 질병 각각과 현재 약물의 상호 작용 반환
        # self.out = nn.Linear(128, 1512)     

        self.drop = nn.Dropout(p=0.1)

    def forward(self, x):
        encode_smiles = x

        FC1 = self.relu(self.fc1(x))
        FC1 = self.drop(FC1)
        FC2 = self.relu(self.fc2(FC1))
        FC2 = self.drop(FC2)
        FC3 = self.relu(self.fc3(FC2))
        FC3 = self.drop(FC3)
        predictions = self.out(FC3)

        return torch.sigmoid(predictions)

## PDIS 예측 모델에 대한 클래스
class EarlyStopping_pdis:
    def __init__(self, patience=15, verbose=False, fold_info=0, epoch_info=0, log_info='empty', delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.fold_info = fold_info
        self.epoch_info = epoch_info
        self.log_info = log_info

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, self.fold_info, self.epoch_info, self.log_info)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, fold_info, epoch_info, log_info):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        save_path = os.path.join(log_info, f'pdis_{fold_info}_{epoch_info}_checkpoint.pt')
        torch.save(model.state_dict(), save_path)
        self.val_loss_min = val_loss

def loadDataset_pdis(X, labels, batch_size):
    x_len = len(X)

    if(x_len<batch_size):
        data_one = [X]
        data_label = [labels]
        batch_len=1
    else:
        batch_len = math.floor(x_len/batch_size)

        data_one = []
        data_label = []
        idx = 0
        for i in range(batch_len):
            tmp_idx = idx+batch_size
            tmp_x = X[idx:tmp_idx]
            data_one.append(tmp_x)
                
            tmp_label = labels[idx:tmp_idx]
            data_label.append(tmp_label)
            idx = idx+batch_size
    
    return data_one, data_label, batch_len

class pdisease_model(nn.Module):
    """Protein-Disease Interaction(PDIS) 모델"""
    def __init__(self, PVEC_SIZE):
        super(pdisease_model, self).__init__()
        self.relu = nn.ReLU()
        self.maxpool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Linear(PVEC_SIZE, 4096)
        self.fc2 = nn.Linear(4096, 2048)
        self.fc3 = nn.Linear(2048, 1024)
        self.out = nn.Linear(1024, 5603)    # 데이터셋 내 포함된, 단백질 연관 총 질병의 개수 5603개
        self.drop = nn.Dropout(p=0.1)

    def forward(self,x):
        encode_smiles = x

        FC1 = self.relu(self.fc1(x))
        FC1 = self.drop(FC1)
        FC2 = self.relu(self.fc2(FC1))
        FC2 = self.drop(FC2)
        FC3 = self.relu(self.fc3(FC2))
        FC3 = self.drop(FC3)
        predictions = self.out(FC3)

        return torch.sigmoid(predictions)

def split_folds_into_chunks(num_folds, num_gpus):
    """10개의 폴드를 4개 GPU에 고르게 분배한다"""
    folds = list(range(num_folds))
    folds_per_gpu = math.ceil(num_folds / num_gpus)

    fold_chunks = []
    for i in range(num_gpus):
        start_idx = i * folds_per_gpu
        end_idx = min((i + 1) * folds_per_gpu, num_folds)
        fold_chunks.append(folds[start_idx:end_idx])
        
    return fold_chunks
def debug_data_integrity(rank, dvec, pvec, Y_DTI, foldind):
    """멀티프로세싱 환경에서 데이터 무결성 검증"""
    print(f"🔍 Process {rank}, Fold {foldind} Data Integrity Check:")
    print(f"  dvec shape: {dvec.shape}")
    print(f"  pvec shape: {pvec.shape}") 
    print(f"  Y_DTI shape: {Y_DTI.shape}")
    print(f"  Y_DTI unique values: {np.unique(Y_DTI)}")
    print(f"  Y_DTI positive ratio: {np.sum(Y_DTI) / Y_DTI.size:.4f}")
    
    # 데이터 무결성 검증
    if np.all(Y_DTI == 0) or np.all(Y_DTI == 1):
        print(f"❌ CRITICAL: Y_DTI has only one class in process {rank}!")
        return False
    
    if np.any(np.isnan(dvec)) or np.any(np.isnan(pvec)):
        print(f"❌ CRITICAL: NaN values found in features!")
        return False
        
    print(f"✅ Data integrity check passed for Process {rank}")
    return True

def debug_auxiliary_outputs(rank, model_name, model_outputs, device):
    """보조 모델 출력 검증"""
    print(f"🔍 Process {rank} - {model_name} Model Output Check:")
    if isinstance(model_outputs, list) and len(model_outputs) > 0:
        sample_output = model_outputs[0]
        print(f"  Output range: {np.min(sample_output):.4f} ~ {np.max(sample_output):.4f}")
        print(f"  All zeros?: {np.allclose(sample_output, 0)}")
        if np.allclose(sample_output, 0):
            print(f"❌ {model_name} 모델이 의미없는 출력 생성!")
            return False
    print(f"✅ {model_name} output check passed")
    return True

def train_single_fold_parallel(rank, world_size, fold_chunks, dvec, pvec, Y_DTI, ddivec, dsevec, disvec, pdisvec, 
                              label_row_inds, label_col_inds, train_index, valid_index, test_index, FLAGS, results_dir):
    """각 프로세스가 담당 fold들을 처리하는 함수"""
    try:
        setup(rank, world_size)
        
        # 각 프로세스별로 디바이스 설정
        device = torch.device(f"cuda:{rank}")

        # 🔥 추가: 데이터 무결성 검증
        if not debug_data_integrity(rank, dvec, pvec, Y_DTI, -1):
            print(f"❌ Process {rank}: Data integrity check failed!")
            return
        
        epoch = FLAGS.num_epoch         ## default 100
        batchsz = FLAGS.batch_size      ## default 64
        tmp_log = FLAGS.output_path     ## tmp_log가 전체 출력 폴더 경로를 가지도록 설정

        # 누락된 변수 할당 추가
        labeled_sets = train_index
        val_sets = valid_index
        test_sets = test_index
        XT = pvec       ## 단백질 특징 벡터

        all_predictions = [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]] 
        all_losses = [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]

        # 🔥 추가: 약물별 AUC 결과를 저장할 리스트
        drug_wise_results = []  # 각 약물별 상세 결과

        ## 이 프로세스가 담당하는 fold들의 결과를 저장할 리스트
        ddi_test_aucs = []
        dse_test_aucs = []
        dis_test_aucs = []

        pdis_test_aucs = []
        dti_test_aucs = []

        # 이 프로세스가 처리할 fold 인덱스들 가져오기
        fold_indices = fold_chunks[rank]
        print(f"Process {rank} starting folds: {fold_indices}")

        ## 이 프로세스가 담당하는 fold들만 처리
        for fold_idx, foldind in enumerate(fold_indices):
            print(f"\n{'='*60}")
            print(f"Process {rank}: Starting Fold {foldind} ({fold_idx+1}/{len(fold_indices)} assigned to this GPU)")
            print(f"{'='*60}")
            
            ## fold 별 데이터를 먼저 필터링한다
            valinds = val_sets[foldind]
            labeledinds = labeled_sets[foldind]
            testinds = test_sets[foldind]

            # DDI 모델 학습 (기존 로직과 동일하지만 device 적용)
            print(f"Process {rank}: Starting DDI model training for fold {foldind}")
        
            ### DDI 예측 모델 학습 및 특징 추출
            trrows = label_row_inds[labeledinds]        ## 학습 세트에 포함수는 상호작용 쌍의 약물 위치 정보
            trcols = label_col_inds[labeledinds]        ## 학습 세트에 포함되는 상호작용 쌍의 표적 리스트
            train_drugs_ddi, train_Y = prepare_interaction_pairs_ddi(ddivec, trrows)
        
            terows = label_row_inds[valinds]
            tecols = label_col_inds[valinds]
            val_drugs_ddi, val_Y = prepare_interaction_pairs_ddi(ddivec, terows)

            testrows = label_row_inds[testinds]
            testcols = label_col_inds[testinds]
            test_drugs_ddi, test_Y = prepare_interaction_pairs_ddi(ddivec, testrows)

            # print("--- Shape Verification for ddi_model ---")
            # print(f"Shape of train_drugs: {train_drugs_ddi.shape}")
            # print(f"Shape of val_drugs: {val_drugs_ddi.shape}")
            # print(f"Shape of test_drugs: {test_drugs_ddi.shape}")
            # print("------------------------------------")

            tmp_drugs = []
            for i in range(0, len(test_drugs_ddi)):
                test_drugs_ddi[i][300:] = 0
                tmp_drugs.append(list(test_drugs_ddi[i][:300]))
            tmp_drugs = np.stack(tmp_drugs)

            ddi_dat, ddi_lab, ddi_num = loadDataset_ddi(train_drugs_ddi, train_Y, batchsz)
            ddi_val_dat, ddi_val_lab, ddi_val_num = loadDataset_ddi(val_drugs_ddi, val_Y, batchsz)
            ddi_test_dat, ddi_test_lab, ddi_test_num = loadDataset_ddi(test_drugs_ddi, test_Y, batchsz)

            ddi_model = drugint_model(1007)
            ddi_model.to(device)  # 각 프로세스별 GPU로 이동
            criterion = nn.BCELoss()
            learning_rate = 1e-5
            optimizer = optim.Adam(ddi_model.parameters(), lr=learning_rate)

            auc_vals = 0.0
            ddi_epoch = 1000
            early_stopping_ddi = EarlyStopping_ddi(verbose=True, fold_info=foldind, epoch_info=ddi_epoch, log_info=tmp_log)
            
            for i in range(ddi_epoch):
                # if i % 50 == 0 or i < 10:  # 처음 10개 epoch과 이후 50 epoch마다 출력
                #     print(f"Process {rank}: DDI Fold {foldind} - Epoch {i+1}/{ddi_epoch}")
                ddi_model.train()

                train_running_loss = 0.0
                num_preds_dti = 0
                for j in range(ddi_num):
                    x = ddi_dat[j]
                    label = ddi_lab[j]
                    x = torch.from_numpy(x).float()
                    x = Variable(x).to(device)

                    label = ddi_lab[j]
                    label = torch.FloatTensor(label)
                    label = Variable(label).to(device)

                    # # 🔥 추가: 입력 검증
                    # if torch.any(torch.isnan(x)) or torch.any(torch.isnan(label)):
                    #     print(f"❌ NaN detected in DDI training batch {j}")
                    #     continue

                    outputs = ddi_model(x)
                    
                    loss = criterion(outputs, label).to(device)
                    for name, param in ddi_model.named_parameters():
                        if 'weight' in name:
                            L1_1 = Variable(param, requires_grad=True)
                            L1_2 = torch.norm(L1_1, 2)
                            L1_3 = 10e-4*L1_2
                            loss = loss + L1_3
                    train_running_loss += loss.item()*x.size(0)

                    num_preds_dti += x.size(0)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    # train_running_loss += loss.item()

                epoch_loss0 = train_running_loss/num_preds_dti

                # 검증 과정 (간략화)
                val_preds = []
                val_labels = []

                ddi_model.eval()
                with torch.no_grad():
                    for param in ddi_model.parameters():
                        if param.grad is not None:
                            param -= learning_rate * param.grad
                    val_running_loss = 0.0
                    val_num_preds = 0
                    for j in range(ddi_val_num):
                        x = ddi_val_dat[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)

                        val_label = ddi_val_lab[j]
                        new_label = [i for x in val_label for i in x]
                        val_labels.extend(new_label)
                        val_label = torch.FloatTensor(val_label)
                        val_label = Variable(val_label).to(device)

                        val_outputs = ddi_model(x)

                        val_loss = criterion(val_outputs, val_label).to(device)
                        val_running_loss += val_loss.item()*x.size(0)
                        val_num_preds += x.size(0)

                        val_outputs = val_outputs.view(-1).tolist()

                        val_preds.extend(val_outputs)
                    
                    val_epoch_loss = val_running_loss/val_num_preds
                auc_val = auc_score(val_labels, val_preds)

                # print('DDI prediction training loss: {:.4f}, val_loss : {:.4f}, val_auc: {:.4f}'.format(epoch_loss0, val_epoch_loss, auc_val))
                # print('-' * 10)
                early_stopping_ddi(val_epoch_loss, ddi_model)
                if early_stopping_ddi.early_stop:
                    print("Early stopping")
                    break
                
                # DDI 테스트 및 AUC 계산
                test_preds = []
                test_labels = []
                ddi_testset = []
                ddi_model.eval()

                with torch.no_grad():
                    test_running_loss = 0.0
                    test_num_preds = 0

                    for j in range(0, ddi_test_num):
                        x = ddi_test_dat[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)

                        test_label = ddi_test_lab[j]
                        new_label = [i for x in test_label for i in x]
                        test_labels.extend(new_label)
                        test_label = torch.FloatTensor(test_label)
                        test_label = Variable(test_label).to(device)
                        test_outputs = ddi_model(x)
                        tmp_dis_testset = test_outputs.to(torch.device("cpu")).detach().numpy()
                        ddi_testset.append(tmp_dis_testset)
                        test_loss = criterion(test_outputs, test_label).to(device)
                        test_running_loss += test_loss.item()*x.size(0)
                        test_num_preds += x.size(0)
                        test_outputs = test_outputs.view(-1).tolist()
                        test_preds.extend(test_outputs)
                            
                    test_epoch_loss = test_running_loss/test_num_preds
                test_auc_val = auc_score(test_labels, test_preds)
                # print('DDI prediction test_auc: {:.4f}'.format(test_auc_val))
                # print('-' * 10)
            
            ddi_test_aucs.extend([test_auc_val])
            ddi_testset = np.array(ddi_testset).reshape((-1, 707))

             # 🔥 추가: DDI 출력 검증
            debug_auxiliary_outputs(rank, "DDI", [ddi_testset[0]] if len(ddi_testset) > 0 else [], device)

            ### DSE 예측 모델 학습 및 특징 추출
            print(f"Process {rank}: Starting DSE model training for fold {foldind}")
            trrows = label_row_inds[labeledinds]
            trcols = label_col_inds[labeledinds]
            train_drugs_dse, train_Y = prepare_interaction_pairs_dse(dsevec, trrows)
        
            terows = label_row_inds[valinds]
            tecols = label_col_inds[valinds]
            val_drugs_dse, val_Y = prepare_interaction_pairs_dse(dsevec, terows)

            testrows = label_row_inds[testinds]
            testcols = label_col_inds[testinds]
            test_drugs_dse, test_Y = prepare_interaction_pairs_dse(dsevec, testrows)

            # print("--- Shape Verification for dse_model ---")
            # print(f"Shape of train_drugs: {train_drugs_dse.shape}")
            # print(f"Shape of val_drugs: {val_drugs_dse.shape}")
            # print(f"Shape of test_drugs: {test_drugs_dse.shape}")
            # print("------------------------------------")

            tmp_drugs = []
            for i in range(0, len(test_drugs_dse)):
                test_drugs_dse[i][300:] = 0
                tmp_drugs.append(list(test_drugs_dse[i][:300]))
            tmp_drugs = np.stack(tmp_drugs)

            dse_dat, dse_lab, dse_num = loadDataset_dse(train_drugs_dse, train_Y, batchsz)
            dse_val_dat, dse_val_lab, dse_val_num = loadDataset_dse(val_drugs_dse, val_Y, batchsz)
            dse_test_dat, dse_test_lab, dse_test_num = loadDataset_dse(test_drugs_dse, test_Y, batchsz)

            dse_model = side_model(4492)
            dse_model.to(device)
            criterion = nn.BCELoss()
            learning_rate = 1e-5
            optimizer = optim.Adam(dse_model.parameters(), lr=learning_rate)

            dse_epoch = 70
            early_stopping_dse = EarlyStopping_dse(verbose=True, fold_info=foldind, epoch_info=dse_epoch, log_info=tmp_log)
            
            for i in range(dse_epoch):
                # if i % 10 == 0 or i < 5:  # 처음 5개 epoch과 이후 10 epoch마다 출력
                #     print(f"Process {rank}: DSE Fold {foldind} - Epoch {i+1}/{dse_epoch}")
                dse_model.train()

                train_running_loss = 0.0
                num_preds_dse = 0
                for j in range(0,dse_num):
                    x = dse_dat[j]
                    x = torch.from_numpy(x).float()
                    x = Variable(x).to(device)

                    label = dse_lab[j]
                    label = torch.FloatTensor(label)
                    label = Variable(label).to(device)

                    outputs = dse_model(x)

                    loss = criterion(outputs, label).to(device)
                    for name, param in dse_model.named_parameters():
                        if 'weight' in name:
                            L1_1 = Variable(param, requires_grad=True)
                            L1_2 = torch.norm(L1_1, 2)
                            L1_3 = 10e-4*L1_2
                            loss = loss + L1_3
                    train_running_loss += loss.item()*x.size(0)

                    num_preds_dse += x.size(0)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                epoch_loss0 = train_running_loss/num_preds_dse

                dse_model.eval()
                with torch.no_grad():
                    for param in dse_model.parameters():
                        if param.grad is not None:
                            param -= learning_rate * param.grad
                    val_running_loss = 0.0
                    val_num_preds = 0
                    for j in range(0,dse_val_num):
                        x = dse_val_dat[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)

                        val_label = dse_val_lab[j]
                        new_label = [i for x in val_label for i in x]
                        val_labels.extend(new_label)

                        val_label = torch.FloatTensor(val_label)
                        val_label = Variable(val_label).to(device)

                        val_outputs = dse_model(x)

                        val_loss = criterion(val_outputs, val_label).to(device)
                        val_running_loss += val_loss.item()*x.size(0)
                        val_num_preds += x.size(0)
                        

                        val_outputs = val_outputs.view(-1).tolist()

                        val_preds.extend(val_outputs)

                    val_epoch_loss = val_running_loss/val_num_preds
                auc_val = auc_score(val_labels, val_preds)
                # print('DSE prediction training loss: {:.4f}, val_loss : {:.4f}, val_auc: {:.4f}'.format(epoch_loss0, val_epoch_loss, auc_val))
                # print('-' * 10)
                early_stopping_dse(val_epoch_loss, dse_model)
                if early_stopping_dse.early_stop:
                    print("Early stopping")
                    break
                
                test_preds = []
                test_labels = []
                dse_testset = []

                dse_model.eval()
                with torch.no_grad():
                    test_running_loss = 0.0
                    test_num_preds = 0

                    for j in range(0,dse_test_num):
                        x = dse_test_dat[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)

                        test_label = dse_test_lab[j]
                        new_label = [i for x in test_label for i in x]
                        test_labels.extend(new_label)

                        test_label = torch.FloatTensor(test_label)
                        test_label = Variable(test_label).to(device)

                        test_outputs = dse_model(x)
                        tmp_dse_testset = test_outputs.to(torch.device("cpu")).detach().numpy()
                        dse_testset.append(tmp_dse_testset)

                        test_loss = criterion(test_outputs, test_label).to(device)
                        test_running_loss += test_loss.item()*x.size(0)
                        test_num_preds += x.size(0)

                        test_outputs = test_outputs.view(-1).tolist()
                        test_preds.extend(test_outputs)
                            
                    test_epoch_loss = test_running_loss/test_num_preds
                test_auc_val = auc_score(test_labels, test_preds)
                # print('DSE prediction test_auc: {:.4f}'.format(test_auc_val))
                # print('-' * 10)
            dse_test_aucs.extend([test_auc_val])
            dse_testset = np.array(dse_testset).reshape((-1, 4192))

             # 🔥 추가: DDI 출력 검증
            debug_auxiliary_outputs(rank, "DSE", [dse_testset[0]] if len(dse_testset) > 0 else [], device)


            ### DIS 예측 모델 학습 및 특징 추출
            print(f"Process {rank}: Starting DIS model training for fold {foldind}")
            trrows = label_row_inds[labeledinds]
            trcols = label_col_inds[labeledinds]

            terows = label_row_inds[valinds]
            tecols = label_col_inds[valinds]

            testrows = label_row_inds[testinds]
            testcols = label_col_inds[testinds]

            train_drugs_dis, train_Y = prepare_interaction_pairs_dis(disvec, trrows)
            val_drugs_dis, val_Y = prepare_interaction_pairs_dis(disvec, terows)
            test_drugs_dis, test_Y = prepare_interaction_pairs_dis(disvec, testrows)

            tmp_drugs = []
            for i in range(0, len(test_drugs_dis)):
                test_drugs_dis[i][300:] = 0
                tmp_drugs.append(list(test_drugs_dis[i][:300]))
            tmp_drugs = np.stack(tmp_drugs)

            dis_dat, dis_lab, dis_num = loadDataset_dis(train_drugs_dis, train_Y, batchsz)
            dis_val_dat, dis_val_lab, dis_val_num = loadDataset_dis(val_drugs_dis, val_Y, batchsz)
            dis_test_dat, dis_test_lab, dis_test_num = loadDataset_dis(test_drugs_dis, test_Y, batchsz)

            dis_model = disease_model(5903)
            dis_model.to(device)
            criterion = nn.BCELoss()
            learning_rate = 1e-5
            optimizer = optim.Adam(dis_model.parameters(), lr=learning_rate)

            dis_epoch = 1000
            early_stopping_dis = EarlyStopping_dis(verbose=True, fold_info=foldind, epoch_info=dis_epoch, log_info=tmp_log)
            
            # print(f"Process {rank}: Starting DIS model training for fold {foldind}")
            for i in range(dis_epoch):
                # if i % 50 == 0 or i < 10:  # 처음 10개 epoch과 이후 50 epoch마다 출력
                #     print(f"Process {rank}: DIS Fold {foldind} - Epoch {i+1}/{dis_epoch}")
                dis_model.train()
                train_running_loss = 0.0
                num_preds_dis = 0
                for j in range(0, dis_num):
                    x = dis_dat[j]
                    x = torch.from_numpy(x).float()
                    x = Variable(x).to(device)

                    label = dis_lab[j]
                    label = torch.FloatTensor(label)
                    label = Variable(label).to(device)

                    output = dis_model(x)

                    loss = criterion(output, label).to(device)
                    for name, param in dis_model.named_parameters():
                        if 'weight' in name:
                            L1_1 = Variable(param, requires_grad=True)
                            L1_2 = torch.norm(L1_1, 2)
                            L1_3 = 10e-4*L1_2
                            loss = loss + L1_3
                    train_running_loss += loss.item()*x.size(0)

                    num_preds_dis += x.size(0)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                epoch_loss0 = train_running_loss/num_preds_dis
                
                val_preds = []
                val_labels = []

                dis_model.eval()
                with torch.no_grad():
                    for param in dis_model.parameters():
                        if param.grad is not None:
                            param -= learning_rate * param.grad
                    val_running_loss = 0.0
                    val_num_preds = 0
                    
                    for j in range(0,dis_val_num):
                        x = dis_val_dat[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)

                        val_label = dis_val_lab[j]
                        new_label = [i for x in val_label for i in x]
                        val_labels.extend(new_label)

                        val_label = torch.FloatTensor(val_label)
                        val_label = Variable(val_label).to(device)

                        val_outputs = dis_model(x)

                        val_loss = criterion(val_outputs, val_label).to(device)
                        val_running_loss += val_loss.item()*x.size(0)
                        val_num_preds += x.size(0)

                        val_outputs = val_outputs.view(-1).tolist()

                        val_preds.extend(val_outputs)

                    val_epoch_loss = val_running_loss/val_num_preds
                auc_val = auc_score(val_labels, val_preds)

                # print('DIS prediction training loss: {:.4f}, val_loss : {:.4f}, val_auc: {:.4f}'.format(epoch_loss0, val_epoch_loss, auc_val))
                # print('-' * 10)
                early_stopping_dis(val_epoch_loss, dis_model)
                if early_stopping_dis.early_stop:
                    print("Early stopping")
                    break
                
                test_preds = []
                test_labels = []
                dis_testset = []

                # DIS 테스트
                dis_model.eval()

                with torch.no_grad():
                    test_running_loss = 0.0
                    test_num_preds = 0

                    for j in range(dis_test_num):
                        x = dis_test_dat[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)
                    
                        test_label = dis_test_lab[j]
                        new_label = [i for x in test_label for i in x]
                        test_labels.extend(new_label)
                        
                        test_label = torch.FloatTensor(test_label)
                        test_label = Variable(test_label).to(device)

                        test_outputs = dis_model(x)
                        tmp_dis_testset = test_outputs.to(torch.device("cpu")).detach().numpy()
                        dis_testset.append(tmp_dis_testset)

                        test_loss = criterion(test_outputs, test_label).to(device)
                        test_running_loss += test_loss.item()*x.size(0)
                        test_num_preds += x.size(0)

                        test_outputs = test_outputs.view(-1).tolist()
                        test_preds.extend(test_outputs)

                    test_epoch_loss = test_running_loss/test_num_preds
                test_auc_val = auc_score(test_labels, test_preds)
                # print('DIS prediction test_auc: {:.4f}'.format(test_auc_val))
                # print('-' * 10)
            dis_test_aucs.extend([test_auc_val])
            dis_testset = np.array(dis_testset).reshape((-1, 5603))

             # 🔥 추가: DIS 출력 검증
            debug_auxiliary_outputs(rank, "DIS", [dis_testset[0]] if len(dis_testset) > 0 else [], device)

            ### PDIS 예측 모델 학습 및 특징 추출
            print(f"Process {rank}: Starting PDIS model training for fold {foldind}")
            trrows = label_row_inds[labeledinds]
            trcols = label_col_inds[labeledinds]
            train_prots, train_Y = prepare_interaction_pairs_pdis(pdisvec, trcols)
        
            terows = label_row_inds[valinds]
            tecols = label_col_inds[valinds]

            val_prots, val_Y = prepare_interaction_pairs_pdis(pdisvec, tecols)

            testrows = label_row_inds[testinds]
            testcols = label_col_inds[testinds]

            test_prots, test_Y = prepare_interaction_pairs_pdis(pdisvec, testcols)

            for i in range(0, len(test_prots)):
                test_prots[i][100:] = 0

            pdis_dat, pdis_lab, pdis_num = loadDataset_pdis(train_prots, train_Y, batchsz)
            pdis_val_dat, pdis_val_lab, pdis_val_num = loadDataset_pdis(val_prots, val_Y, batchsz)
            pdis_test_dat, pdis_test_lab, pdis_test_num = loadDataset_pdis(test_prots, test_Y, batchsz)

            pdis_model = pdisease_model(5703)
            pdis_model.to(device)
            criterion = nn.BCELoss()
            learning_rate = 1e-5
            optimizer = optim.Adam(pdis_model.parameters(), lr=learning_rate)

            pdis_epoch = 30
            early_stopping_pdis = EarlyStopping_pdis(verbose=True, fold_info=foldind, epoch_info=pdis_epoch, log_info=tmp_log)
            
            print(f"Process {rank}: Starting PDIS model training for fold {foldind}")
            for i in range(pdis_epoch):
                # if i % 5 == 0 or i < 3:  # 처음 3개 epoch과 이후 5 epoch마다 출력
                #     print(f"Process {rank}: PDIS Fold {foldind} - Epoch {i+1}/{pdis_epoch}")
                pdis_model.train()

                train_running_loss = 0.0
                num_preds_pdis = 0
                for j in range(0,pdis_num):
                    x = pdis_dat[j]
                    x = torch.from_numpy(x).float()
                    x = Variable(x).to(device)

                    label = pdis_lab[j]
                    label = torch.FloatTensor(label)
                    label = Variable(label).to(device)

                    outputs = pdis_model(x)

                    loss = criterion(outputs, label).to(device)
                    for name, param in pdis_model.named_parameters():
                        if 'weight' in name:
                            L1_1 = Variable(param, requires_grad=True)
                            L1_2 = torch.norm(L1_1, 2)
                            L1_3 = 10e-4*L1_2
                            loss = loss + L1_3
                    train_running_loss += loss.item()*x.size(0)

                    num_preds_pdis += x.size(0)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                epoch_loss0 = train_running_loss/num_preds_pdis

                val_preds = []
                val_labels = []

                pdis_model.eval()
                with torch.no_grad():
                    for param in pdis_model.parameters():
                        if param.grad is not None:
                            param -= learning_rate * param.grad
                    val_running_loss = 0.0
                    val_num_preds = 0
                    
                    for j in range(0,pdis_val_num):
                        x = pdis_val_dat[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)

                        val_label = pdis_val_lab[j]
                        new_label = [i for x in val_label for i in x]
                        val_labels.extend(new_label)

                        val_label = torch.FloatTensor(val_label)
                        val_label = Variable(val_label).to(device)

                        val_outputs = pdis_model(x)

                        val_loss = criterion(val_outputs, val_label).to(device)
                        val_running_loss += val_loss.item()*x.size(0)
                        val_num_preds += x.size(0)
                        

                        val_outputs = val_outputs.view(-1).tolist()

                        val_preds.extend(val_outputs)

                    val_epoch_loss = val_running_loss/val_num_preds
                auc_val = auc_score(val_labels, val_preds)

                # print('PDIS prediction training loss: {:.4f}, val_loss : {:.4f}, val_auc: {:.4f}'.format(epoch_loss0, val_epoch_loss, auc_val))
                # print('-' * 10)
                early_stopping_pdis(val_epoch_loss, pdis_model)
                if early_stopping_pdis.early_stop:
                    print("Early stopping")
                    break
                    
                test_preds = []
                test_labels = []
                pdis_testset = []

                # PDIS 테스트
                pdis_model.eval()

                with torch.no_grad():
                    test_running_loss = 0.0
                    test_num_preds = 0


                    for j in range(0,pdis_test_num):
                        x = pdis_test_dat[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)

                        test_label = pdis_test_lab[j]
                        new_label = [i for x in test_label for i in x]
                        test_labels.extend(new_label)

                        test_label = torch.FloatTensor(test_label)
                        test_label = Variable(test_label).to(device)

                        test_outputs = pdis_model(x)        ## PDIS 예측 모델 돌리기
                        tmp_dis_testset = test_outputs.to(torch.device("cpu")).detach().numpy()
                        pdis_testset.append(tmp_dis_testset)        ## 배치별 예측 결과

                        test_loss = criterion(test_outputs, test_label).to(device)
                        test_running_loss += test_loss.item()*x.size(0)
                        test_num_preds += x.size(0)

                        test_outputs = test_outputs.view(-1).tolist()
                        test_preds.extend(test_outputs)
                            
                    test_epoch_loss = test_running_loss/test_num_preds
                # test_auc_val = auc_score(test_labels, test_preds)
                # print('PDIS prediction test_auc: {:.4f}'.format(test_auc_val))
                # print('-' * 10)
            pdis_test_aucs.extend([test_auc_val])
            pdis_testset = np.array(pdis_testset).reshape((-1,5603))        ## PDIS 모델의 예측 결과를 형변환 

             # 🔥 추가: DDI 출력 검증
            debug_auxiliary_outputs(rank, "PDIS", [pdis_testset[0]] if len(pdis_testset) > 0 else [], device)

            ### 최종 DTI 예측 모델 학습 및 평가
            print(f"Process {rank}: Starting DTI model training for fold {foldind}")
            
            # DTI 데이터셋 준비
            train_drugs_dti, train_prots_dti, train_Y_dti = prepare_interaction_pairs(dvec, pvec, Y_DTI, trrows, trcols, 0)
            val_drugs_dti, val_prots_dti, val_Y_dti = prepare_interaction_pairs(dvec, pvec, Y_DTI, terows, tecols, 0)
            test_drugs_dti, test_prots_dti, test_Y_dti = prepare_interaction_pairs(dvec, pvec, Y_DTI, testrows, testcols, 0)

            #############################drugs start! (약물 단백질 상호작용 예측 시작)
            """Train, Valid 단계는 실제 알고 있는 이종 정보 그대로 사용,
                Test 단계는 DNN 기반으로 새로 예측한 이종 정보를 사용"""
            # Test용 약물 특징 처리 (학습된 모델들로 이종정보 예측)
            tmp_drugs = []
            for i in range(0, len(test_drugs_dti)):
                test_drugs_dti[i][300:] = 0  # 기존 이종정보 리셋
                tmp_drugs.append(list(test_drugs_dti[i][:300]))

            ## 1. pre-trained DDI 모델을 활용한 특징 생성
            init_ddi_vec = [0 for i in range(707)]
            ddi_vec=[]
            for i in range(0, len(test_drugs_dti)):
                tmp_ddi_vec = tmp_drugs[i]+init_ddi_vec     ## 300차원 약물 특성 + 707차원의 영벡터
                ddi_vec.append(tmp_ddi_vec)

            ddi_model.eval()
            with torch.no_grad():
                for param in ddi_model.parameters():
                    if param.grad is not None:
                        param -= learning_rate * param.grad
                pretrained_ddi_vec = []
                for i in range(0, len(test_drugs_dti)):
                    y= ddi_vec[i]
                    y = torch.from_numpy(np.asarray(y)).float()
                    y = Variable(y).to(device)
                    y_output = ddi_model(y)
                    y_output = y_output.detach().cpu().tolist()
                    pretrained_ddi_vec.append(y_output)

            ## 2. pre-trained DSE 모델을 활용한 특징 생성
            init_se_vec = [0 for i in range(4192)]

            se_vec=[]
            for i in range(0, len(test_drugs_dti)):
                tmp_se_vec = tmp_drugs[i]+init_se_vec     ## 300차원 약물 특성 + 4192차원의 영벡터
                se_vec.append(tmp_se_vec)

            dse_model.eval()
            with torch.no_grad():
                for param in dse_model.parameters():
                    if param.grad is not None:
                        param -= learning_rate * param.grad
                pretrained_dse_vec = []
                for i in range(0, len(test_drugs_dti)):
                    y= se_vec[i]
                    y = torch.from_numpy(np.asarray(y)).float()
                    y = Variable(y).to(device)
                    y_output = dse_model(y)
                    y_output = y_output.detach().cpu().tolist()
                    pretrained_dse_vec.append(y_output)

            ## 3. pre-trained DIS 모델을 활용한 특징 생성
            init_dis_vec = [0 for i in range(5603)]
            
            dis_vec=[]
            for i in range(0, len(test_drugs_dti)):
                tmp_dis_vec = tmp_drugs[i]+init_dis_vec
                dis_vec.append(tmp_dis_vec)

            dis_model.eval()
            with torch.no_grad():
                for param in dis_model.parameters():
                    if param.grad is not None:
                        param -= learning_rate * param.grad
                pretrained_dis_vec = []
                for i in range(0, len(test_drugs_dti)):
                    y= dis_vec[i]
                    y = torch.from_numpy(np.asarray(y)).float()
                    y = Variable(y).to(device)
                    y_output = dis_model(y)
                    y_output = y_output.detach().cpu().tolist()
                    pretrained_dis_vec.append(y_output)

            ## 최종 예측된 확장 특징의 결합!!
            additional_vec_test = []
            for i in range(0, len(test_drugs_dti)):
                tmp_add_vec = pretrained_ddi_vec[i] + pretrained_dse_vec[i] + pretrained_dis_vec[i]
                additional_vec_test.append(tmp_add_vec)
            
            test_drugs_final = np.asarray(tmp_drugs)              ## 기본 약물의 특징(300차원)
            test_drugall_final = np.asarray(additional_vec_test)       ## 기본 약물 특징 + 약물의 이종 정보 합친 것

            ############################################### train_drugs
            tmp_drugs_train = []
            for i in range(0, len(train_drugs_dti)):
                tmp_drugs_train.append(list(train_drugs_dti[i][:300]))
            
            additional_vec_train = []
            for i in range(0, len(train_drugs_dti)):
                tmp_add_vec = train_drugs_dti[i][300:]
                additional_vec_train.append(tmp_add_vec)

            train_drugs_final = np.asarray(tmp_drugs_train)
            train_drugall_final = np.asarray(additional_vec_train)

            ######################################## val_drugs
            tmp_drugs_val = []
            for i in range(0, len(val_drugs_dti)):
                tmp_drugs_val.append(list(val_drugs_dti[i][:300]))
            
            additional_vec_val = []
            for i in range(0, len(val_drugs_dti)):
                tmp_add_vec = val_drugs_dti[i][300:]
                additional_vec_val.append(tmp_add_vec)

            val_drugs_final = np.asarray(tmp_drugs_val)
            val_drugall_final = np.asarray(additional_vec_val)

            # 기본 단백질 특징 추출을 위해 가공
            scaler = MinMaxScaler()

            ## 단백질 유사도 특징 추출
            t_psim_vecs = []
            for i in range(0, len(test_prots_dti)):
                t_psim_vecs.append(list(test_prots_dti[i][1589:3078]))
            
            ## 추출한 유사도 특징을 정규화 과정을 거쳐 준다
            psim_vecs = []
            for i in range(0, len(test_prots_dti)):
                sim_x = np.array(t_psim_vecs[i]).reshape(-1,1)
                tmp_x = scaler.fit_transform(sim_x)
                tmp_simvec = list(tmp_x.flat)
                psim_vecs.append(tmp_simvec)
            
            ## 단백질-단백질 상호작용(PPI) 특징 추출
            t_ppi_vecs = []
            for i in range(0, len(test_prots_dti)):
                t_ppi_vecs.append(list(test_prots_dti[i][100:1589]))
            
            ## 단백질의 고유 기본 특징(ProtVec) 추출
            tmp_proteins = []
            for i in range(0, len(test_prots_dti)):
                #test_prots[i][100:] = 0
                tmp_proteins.append(list(test_prots_dti[i][:100]))
            
            # PDIS 모델로 단백질 특징 생성
            init_pdis_vec = [0 for i in range(5603)]
            pdis_vec = []
            for i in range(0, len(test_prots_dti)):
                tmp_pdis_vec = tmp_proteins[i] + init_pdis_vec
                pdis_vec.append(tmp_pdis_vec)

            pdis_model.eval()
            with torch.no_grad():
                for param in pdis_model.parameters():
                    if param.grad is not None:
                        param -= learning_rate * param.grad
                pretrained_dis_vec = []
                for i in range(0, len(test_prots_dti)):
                    y= pdis_vec[i]
                    y = torch.from_numpy(np.asarray(y)).float()
                    y = Variable(y).to(device)
                    y_output = pdis_model(y)
                    y_output = y_output.detach().cpu().tolist()
                    pretrained_dis_vec.append(y_output)

            additional_vec = []
            for i in range(0, len(test_prots_dti)):
                tmp_add_vec = t_ppi_vecs[i] + psim_vecs[i] + pretrained_dis_vec[i]
                additional_vec.append(tmp_add_vec)

            test_prots = np.asarray(tmp_proteins)
            test_protall = np.asarray(additional_vec)

            #######################################train_proteins
            tmp_proteins = []
            for i in range(0, len(train_prots_dti)):
                #train_prots[i][100:] = 0
                tmp_proteins.append(list(train_prots_dti[i][:100]))

            init_pdis_vec = [0 for i in range(5603)]
            pdis_vec=[]
            for i in range(0, len(train_prots_dti)):
                tmp_dis_vec = tmp_proteins[i]+init_pdis_vec
                pdis_vec.append(tmp_dis_vec)

            pdis_model.eval()
            with torch.no_grad():
                for param in pdis_model.parameters():
                    if param.grad is not None:
                        param -= learning_rate * param.grad
                pretrained_dis_vec = []
                for i in range(0, len(train_prots_dti)):
                    y= pdis_vec[i]
                    y = torch.from_numpy(np.asarray(y)).float()
                    y = Variable(y).to(device)
                    y_output = pdis_model(y)
                    y_output = y_output.detach().cpu().tolist()
                    pretrained_dis_vec.append(y_output)
        
            t_psim_vecs = []
            for i in range(0, len(train_prots_dti)):
                t_psim_vecs.append(list(train_prots[i][1589:3078]))
            
            psim_vecs = []
            for i in range(0, len(train_prots_dti)):
                sim_x = np.array(t_psim_vecs[i]).reshape(-1,1)
                tmp_x = scaler.fit_transform(sim_x)
                tmp_simvec = list(tmp_x.flat)
                psim_vecs.append(tmp_simvec)
            
            for i in range(0, len(train_prots_dti)):
                train_prots_dti[i][1589:3078] = psim_vecs[i]
                train_prots_dti[i][3078:] = pretrained_dis_vec[i]

            additional_vec = []
            for i in range(0, len(train_prots_dti)):
                tmp_add_vec = train_prots_dti[i][100:]
                additional_vec.append(tmp_add_vec)
            
            train_prots = np.asarray(tmp_proteins)
            train_protall = np.asarray(additional_vec)

            # test_prots_final = np.asarray(tmp_proteins)  # 기본 단백질 특징(100차원)
            # test_protall_final = np.asarray(additional_vec)  # 이종정보 포함

            ##################################val_proteins
            tmp_proteins = []
            for i in range(0, len(val_prots_dti)):
                #val_prots[i][100:] = 0
                tmp_proteins.append(list(val_prots_dti[i][:100]))
            
            init_pdis_vec = [0 for i in range(5603)]
            pdis_vec=[]
            for i in range(0, len(val_prots_dti)):
                tmp_dis_vec = tmp_proteins[i]+init_pdis_vec
                pdis_vec.append(tmp_dis_vec)

            pdis_model.eval()
            with torch.no_grad():
                for param in pdis_model.parameters():
                    if param.grad is not None:
                        param -= learning_rate * param.grad
                pretrained_dis_vec = []
                for i in range(0, len(val_prots_dti)):
                    y= pdis_vec[i]
                    y = torch.from_numpy(np.asarray(y)).float()
                    y = Variable(y).to(device)
                    y_output = pdis_model(y)
                    y_output = y_output.detach().cpu().tolist()
                    pretrained_dis_vec.append(y_output)
        
            t_psim_vecs = []
            for i in range(0, len(val_prots_dti)):
                t_psim_vecs.append(list(val_prots_dti[i][1589:3078]))
            
            psim_vecs = []
            for i in range(0, len(val_prots_dti)):
                sim_x = np.array(t_psim_vecs[i]).reshape(-1,1)
                tmp_x = scaler.fit_transform(sim_x)
                tmp_simvec = list(tmp_x.flat)
                psim_vecs.append(tmp_simvec)

            for i in range(0, len(val_prots_dti)):
                val_prots_dti[i][1589:3078] = psim_vecs[i]
                val_prots_dti[i][3078:] = pretrained_dis_vec[i]

            additional_vec = []
            for i in range(0, len(val_prots_dti)):
                tmp_add_vec = val_prots_dti[i][100:]
                additional_vec.append(tmp_add_vec)
            
            val_prots = np.asarray(tmp_proteins)
            val_protall = np.asarray(additional_vec)

            # DTI 모델 학습을 위한 데이터셋 준비
            dat_all, lab, num, ct = loadDataset_dti(train_drugs_final, train_prots, train_drugall_final, train_protall, train_Y_dti, batchsz)
            val_dat_all, val_lab, val_num, val_ct = loadDataset_dti(val_drugs_final, val_prots, val_drugall_final, val_protall, val_Y_dti, batchsz)
            test_dat_all, test_lab, test_num, test_ct = loadDataset_dti(test_drugs_final, test_prots, test_drugall_final, test_protall, test_Y_dti, batchsz)

            dvec_size = 300
            #dvec=300, ddi:707, dse:4192, ddis:5603 = 6711
            pvec_size = 100
            #pvec=100, ppi:1489, psim:1489, pdis:5603 = 8681

            print('-' * 10)
            start = time.time()

            ## 최종적인 DTI 예측 모델 설정
            model = dta_model(dvec_size, pvec_size, 19483)
            model.to(device)
            criterion = nn.BCELoss()        ### 손실함수는 Binary Cross Entropy(이진 분류)
            learning_rate = 1e-5
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)        ## Adam Optimizer 활용
            
            print(f"Process {rank}: DTI model training started")
            
            auc_vals = 0.0
            early_stopping = EarlyStopping(verbose=True, fold_info=foldind, epoch_info=epoch, log_info=tmp_log)     ## 조기 종료 설정(val_loss가 일정 기간동안 개선 안 될 경우)
            for i in range(epoch):
                model.train()
                # print('Epoch {}/{}'.format(i, epoch - 1))

                running_loss_dti = 0.0
                num_preds_dti = 0

                running_loss = 0.0
                for j in range(0, num):
                    ## 전체 통합 특징벡터의 미니 배치를 input으로 준비
                    x = dat_all[j]
                    x = torch.from_numpy(x).float()
                    x = Variable(x).to(device)

                    ## DTI에 대한 정답 레이블도 Tensor 형태로 변환한다
                    label = lab[j]
                    label = torch.FloatTensor(label)
                    label = Variable(label).to(device)
                    label = label.view(-1, 1)
                    # label = label.view(len(label), 1)

                    ## 순전파 계산(DTI 예측 모델)
                    outputs = model(x)

                    ## 손실 함수 계산 
                    loss_dti = criterion(outputs, label).to(device)

                    ## L2 규제를 추가한다
                    for name, param in model.named_parameters():
                        if 'weight' in name:
                            L1_1 = Variable(param, requires_grad=True)
                            L1_2 = torch.norm(L1_1, 2)
                            L1_3 = learning_rate*L1_2
                            loss_dti = loss_dti + L1_3
                    running_loss_dti += loss_dti.item()*x.size(0)

                    num_preds_dti += x.size(0)

                    ## 역전파 계산 및 가중치 업데이트
                    optimizer.zero_grad()
                    loss_dti.backward()
                    optimizer.step()

                epoch_loss0 = running_loss_dti/num_preds_dti

                ## train loop가 끝난 후에는, valid set를 통해 검증 절차를 거친다!!
                val_preds = []
                val_labels = []

                val_preds_ddi = []
                val_labels_ddi = []

                model.eval()
                with torch.no_grad():       ## 평가 모드이므로 가중치 업데이트를 막는다!!
                    for param in model.parameters():
                        if param.grad is not None:
                            param -= learning_rate * param.grad
                    val_running_loss = 0.0
                    val_num_preds = 0
                    for j in range(0, val_num):
                        ## 전체 통합 검증용 특징벡터의 미니 배치를 input으로 준비
                        x = val_dat_all[j]
                        x = torch.from_numpy(x).float()
                        x = Variable(x).to(device)

                        ## DTI에 대한 정답 레이블도 Tensor 형태로 변환한다
                        val_label = val_lab[j]
                        val_labels.extend(val_label)

                        val_label = torch.FloatTensor(val_label)
                        val_label = Variable(val_label).to(device)
                        val_label = val_label.view(-1, 1)
                        # val_label = val_label.view(len(val_label), 1)

                        val_outputs = model(x)

                        val_loss = criterion(val_outputs, val_label).to(device)
                        val_running_loss += val_loss.item()*x.size(0)
                        val_num_preds += x.size(0)

                        val_outputs = val_outputs.view(len(val_outputs)).tolist()

                        val_preds.extend(val_outputs)

                    val_epoch_loss = val_running_loss/val_num_preds
                auc_val = auc_score(val_labels, val_preds)
    
                # print('DTI training loss: {:.4f}, val_loss : {:.4f}, val_auc: {:.4f}'.format(epoch_loss0, val_epoch_loss, auc_val))
                # print('-' * 10)
                early_stopping(val_epoch_loss, model)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break

            print("total time :", time.time() - start)

            ## 훈련 절차와 검증 절차를 모두 마치고 나서는, 새로운 데이터셋에 대해 새롭게 테스트를 해 본다(test)
            test_preds = []
            test_labels = []              

            model.eval()
            with torch.no_grad():
                test_running_loss = 0.0
                test_num_preds = 0

                for j in range(0, test_num):
                    x = test_dat_all[j]
                    x = torch.from_numpy(x).float()
                    x = Variable(x).to(device)

                    test_label = test_lab[j]
                    test_labels.extend(test_label)

                    test_label = torch.FloatTensor(test_label)
                    test_label = Variable(test_label).to(device)
                    test_label = test_label.view(-1, 1)
                    # test_label = test_label.view(len(test_label),1)

                    test_outputs = model(x)

                    test_loss = criterion(test_outputs, test_label).to(device)
                    test_running_loss += test_loss.item()*x.size(0)
                    test_num_preds += x.size(0)

                    test_outputs = test_outputs.view(len(test_outputs)).tolist()
                    test_preds.extend(test_outputs)
                            
                test_epoch_loss = test_running_loss/test_num_preds

            # 길이 디버깅 정보 출력
            print(f"Debug - testrows length: {len(testrows)}")
            print(f"Debug - test_preds length: {len(test_preds)}")
            print(f"Debug - test_Y length: {len(test_Y_dti)}")
            print(f"Debug - test_labels length: {len(test_labels)}")
            print(f"Debug - test_num: {test_num}")
        
            ## 모델이 테스트 데이터셋에 대해 생성한 예측 결과와 실제 레이블을 함께 저장한다!!
            saved_data = pd.DataFrame()
            saved_data['test_rows']=testrows
            saved_data['test_preds']=test_preds
            saved_data['test_Y']=test_Y_dti
            path = os.path.join(tmp_log, f"{foldind}_test_predicted_all.csv")
            saved_data.to_csv(path, header=True, index=False)

            uniq_dlist = np.unique(testrows)

            # 🔥 추가: 현재 fold의 약물별 결과를 저장할 리스트
            fold_drug_results = []
                    
            for qnum in range(len(uniq_dlist)):
                tmp_dataset = saved_data.loc[saved_data['test_rows']==uniq_dlist[qnum]]

                # tmp_labels = tmp_dataset['test_Y'].values
                # tmp_preds = tmp_dataset['test_preds'].values
                tmp_labels = np.array(tmp_dataset['test_Y'].values).flatten().astype(float)
                tmp_preds = np.array(tmp_dataset['test_preds'].values).flatten().astype(float)
                tmp_num = np.count_nonzero(tmp_labels)
                if tmp_num != 0:
                    tmp_auc = auc_score(tmp_labels, tmp_preds)
                    tmp_length = len(tmp_dataset)
                    tmp_posnum = len(tmp_dataset)/2
                    tmp_list = [foldind, uniq_dlist[qnum], tmp_auc, tmp_posnum, tmp_length]
                else:
                    tmp_auc = 'NaN'
                    tmp_length = len(tmp_dataset)
                    tmp_posnum = len(tmp_dataset)/2
                    tmp_list = [foldind, uniq_dlist[qnum], tmp_auc, tmp_posnum, tmp_length]

                # 개별 약물별 결과를 실제로 저장?
                fold_drug_results.append(tmp_list)
                
            # 🔥 추가: 약물별 AUC 결과를 저장할 리스트
            drug_wise_results.extend(fold_drug_results)

            # # AUC 계산을 위한 길이 맞춤
            # min_auc_length = min(len(test_labels), len(test_preds))
            # test_labels_for_auc = test_labels[:min_auc_length]
            # test_preds_for_auc = test_preds[:min_auc_length]
            
            test_auc_val = auc_score(test_labels, test_preds)
            print('DTI test_auc: {:.4f}'.format(test_auc_val))
            print('-' * 10)

            plt.figure()
            path = os.path.join(tmp_log, f"DTI_1_1_fold{foldind}_epoch_{epoch}.png")
            fig_title = "DTI(1:1) Fold"+ str(foldind)+ " epoch " +str(epoch)
            group = test_labels
            value = test_preds
            data = {'state':group, 'value':value}
            df = pd.DataFrame(data)
            df.groupby('state').value.hist(bins=200, alpha=0.6)
            plt.ylim(0,10)
            plt.title(fig_title, size=15)
            plt.xlabel('sigmoid value', size=15)
            plt.ylabel('count', size=15)
            plt.legend(['0','1'])
            plt.savefig(path)
            plt.close()

            logging("DTI: Fold = %d, AUC_val = %f, AUC_test = %f, BCE = %f, BCE_val = %f, BCE_test = %f" % (foldind, auc_val, test_auc_val, epoch_loss0, val_epoch_loss, test_epoch_loss), FLAGS)

            all_predictions[0][foldind] = test_auc_val
            all_losses[0][foldind]= test_epoch_loss

        # 🔥 추가: 약물별 결과를 CSV로 저장
        drug_results_df = pd.DataFrame(drug_wise_results, 
                                    columns=['Fold', 'DrugID', 'AUC', 'PosRatio', 'TestCount'])
        drug_results_path = os.path.join(FLAGS.output_path, "drug_wise_performance.csv")
        drug_results_df.to_csv(drug_results_path, index=False)
        
        # 🔥 추가: 약물별 성능 통계 로깅
        valid_aucs = [result[2] for result in drug_wise_results if result[2] != 'NaN']
        if valid_aucs:
            logging(f"Drug-wise AUC Statistics:", FLAGS)
            logging(f"  Mean AUC: {np.mean(valid_aucs):.4f}", FLAGS)
            logging(f"  Std AUC: {np.std(valid_aucs):.4f}", FLAGS)
            logging(f"  Min AUC: {np.min(valid_aucs):.4f}", FLAGS)
            logging(f"  Max AUC: {np.max(valid_aucs):.4f}", FLAGS)
            logging(f"  Drugs with valid predictions: {len(valid_aucs)}", FLAGS)

        # ddi_avg_value = statistics.mean(ddi_test_aucs)
        # logging("---DDI Prediction Results-----", FLAGS)
        # logging("DDI test Performance AUC", FLAGS)
        # logging(ddi_test_aucs, FLAGS)
        # logging("DDI avg = %f" % (ddi_avg_value), FLAGS)

        # dse_avg_value = statistics.mean(dse_test_aucs)
        # logging("---Side-effect Prediction Results-----", FLAGS)
        # logging("DDSE test Performance AUC", FLAGS)
        # logging(dse_test_aucs, FLAGS)
        # logging("DDSE avg = %f" % (dse_avg_value), FLAGS)

        # dis_avg_value = statistics.mean(dis_test_aucs)
        # logging("---Disease Prediction Results-----", FLAGS)
        # logging("DDIS test Performance AUC", FLAGS)
        # logging(dis_test_aucs, FLAGS)
        # logging("DDIS avg = %f" % (dis_avg_value), FLAGS)

        # pdis_avg_value = statistics.mean(pdis_test_aucs)
        # logging("---Protein-disease Prediction Results-----", FLAGS)
        # logging("PDIS test Performance AUC", FLAGS)
        # logging(pdis_test_aucs, FLAGS)
        # logging("PDIS avg = %f" % (pdis_avg_value), FLAGS)

        # DTI의 폴드별 결과를 딕셔너리로 정리합니다.
        dti_metrics_by_fold = {}
        for idx in fold_indices:
            dti_metrics_by_fold[idx] = {
                'dti_auc': all_predictions[0][idx],
                'dti_loss': all_losses[0][idx]
            }

        process_final_metrics = {
            'dti_metrics_by_fold': dti_metrics_by_fold, # DTI 결과만 폴드 인덱스를 키로 저장
            'ddi_aucs': ddi_test_aucs, # 보조 모델 결과는 리스트 전체를 저장
            'dse_aucs': dse_test_aucs,
            'dis_aucs': dis_test_aucs,
            'pdis_aucs': pdis_test_aucs
        }

        result_file_path = os.path.join(results_dir, f"process_{rank}_metrics.pkl")

        # PKL 파일로 저장
        with open(result_file_path, 'wb') as f:
            pickle.dump(process_final_metrics, f)

        # DDP 통신 그룹 해제 (필수)
        dist.destroy_process_group()
    except Exception as e:
        print(f"❌ Process {rank} failed with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


    # return  all_predictions, all_losses


def cross_validation_DTI_parallel(dvec, pvec, Y_DTI, ddivec, dsevec, disvec, pdisvec, 
                                label_row_inds, label_col_inds, train_index, valid_index, test_index, FLAGS):

    # 1. GPU 개수 및 작업 분배 설정
    if torch.cuda.is_available():
        world_size = torch.cuda.device_count() # 사용 가능한 GPU 개수 (예: 4)
    else:
        world_size = 1
        print("경고: CUDA를 사용할 수 없어 단일 CPU 프로세스로 실행합니다.")
        
    num_folds = 10 # 교차 검증 폴드 개수
    
    # 10개의 폴드를 GPU 개수에 맞게 분할
    fold_chunks = split_folds_into_chunks(num_folds, world_size)

    print(f"총 {num_folds}개의 폴드를 {world_size}개의 GPU에 분배합니다.")
    for i in range(world_size):
        print(f"  - GPU {i}: Fold {fold_chunks[i]} 할당")
        
    # 2. 결과 저장을 위한 임시 파일 경로 설정
    # DDP는 결과를 직접 리턴할 수 없으므로, 파일에 저장한 후 메인 프로세스가 로드합니다.
    # 각 프로세스별로 결과를 저장할 임시 폴더를 만듭니다.
    results_dir = os.path.join(FLAGS.output_path, "parallel_results")
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    # 3. 프로세스 생성 (Process Spawning)
    mp.spawn(
        train_single_fold_parallel, # 각 GPU에서 실행될 워커 함수 (사용자님의 수정된 함수)
        args=(world_size, fold_chunks, dvec, pvec, Y_DTI, ddivec, dsevec, disvec, pdisvec, 
              label_row_inds, label_col_inds, train_index, valid_index, test_index, FLAGS, results_dir),
        nprocs=world_size,         # 생성할 프로세스 개수 = GPU 개수
        join=True
    )
    
    # 4. 결과 취합 (Result Aggregation)
    all_predictions = [[0 for _ in range(num_folds)]]
    all_losses = [[0 for _ in range(num_folds)]]
    final_ddi_aucs, final_dse_aucs, final_dis_aucs, final_pdis_aucs = [], [], [], []
    
    # 각 프로세스가 저장한 임시 결과 파일을 로드하여 취합
    for rank in range(world_size):
        result_file = os.path.join(results_dir, f"process_{rank}_metrics.pkl")
        if os.path.exists(result_file):
            with open(result_file, 'rb') as f:
                worker_results = pickle.load(f)
                
            # 1. DTI 결과 취합 (폴드 인덱스를 키로 사용)
            # (워커 함수의 'dti_metrics_by_fold' 키를 사용하도록 변경)
            for foldind, metrics in worker_results['dti_metrics_by_fold'].items():
                all_predictions[0][foldind] = metrics['dti_auc']
                all_losses[0][foldind] = metrics['dti_loss']
                
            # 2. 보조 모델 결과 취합 (PKL 파일당 한 번만 extend)
            final_ddi_aucs.extend(worker_results['ddi_aucs'])
            final_dse_aucs.extend(worker_results['dse_aucs'])
            final_dis_aucs.extend(worker_results['dis_aucs'])
            final_pdis_aucs.extend(worker_results['pdis_aucs'])
        else:
            print(f"경고: Process {rank}의 결과 파일({result_file})을 찾을 수 없습니다.")

    # 5. 최종 로깅 및 평균 계산
    # 보조 모델의 최종 평균 계산
    ddi_avg_value = statistics.mean(final_ddi_aucs)
    logging("---DDI Prediction Results-----", FLAGS)
    logging("DDI test Performance AUC", FLAGS)
    logging(final_ddi_aucs, FLAGS) # 10개 폴드 AUC가 모두 취합된 리스트
    logging("DDI avg = %f" % (ddi_avg_value), FLAGS)

    dse_avg_value = statistics.mean(final_dse_aucs)
    logging("---Side-effect Prediction Results-----", FLAGS)
    logging("DDSE test Performance AUC", FLAGS)
    logging(final_dse_aucs, FLAGS)
    logging("DDSE avg = %f" % (dse_avg_value), FLAGS)

    dis_avg_value = statistics.mean(final_dis_aucs)
    logging("---Disease Prediction Results-----", FLAGS)
    logging("DDIS test Performance AUC", FLAGS)
    logging(final_dis_aucs, FLAGS)
    logging("DDIS avg = %f" % (dis_avg_value), FLAGS)

    pdis_avg_value = statistics.mean(final_pdis_aucs)
    logging("---Protein-disease Prediction Results-----", FLAGS)
    logging("PDIS test Performance AUC", FLAGS)
    logging(final_pdis_aucs, FLAGS)
    logging("PDIS avg = %f" % (pdis_avg_value), FLAGS)

    # DTI 최종 성능 로깅
    avgperf_dti = statistics.mean(all_predictions[0]) # all_predictions[0]는 10개 폴드의 DTI AUC를 담고 있음
    avgloss_dti = statistics.mean(all_losses[0]) # all_losses[0]는 10개 폴드의 DTI BCE를 담고 있음
    testperfs = all_predictions[0]
    testloss = all_losses[0]

    logging("DTI: test Performance AUC", FLAGS)
    logging(testperfs, FLAGS)
    logging("DTI: test Performance BCE", FLAGS)
    logging(testloss, FLAGS)
    logging("DTI: Final Average AUC = %f, Final Average BCE = %f" % (avgperf_dti, avgloss_dti), FLAGS)

    return all_predictions, all_losses

def prepare_interaction_pairs(XD, XT,  Y, rows, cols, state_value):
    """최종 DTI 예측 모델의 데이터셋 준비(인덱스 기반 데이터 추출 + 준비)"""
    ## XD: 전체 약물 특징 데이터
    ## XT: 전체 단백질 특징 데이터
    ## Y: 전체 약물-단백질 상호작용 레이블 행렬
    ## rows, cols: 사용할 특정 약물-단백질 상호작용 쌍의 목록
    ### 다른 함수들과 달리, XD와 XT를 모두 입력받아 데이터 쌍을 만들어 준다...
    drugs = []
    targets = []
    targetscls = []
    affinity=[] 
    
    if state_value==0:
        for pair_ind in range(len(rows)):
            ## 전체 약물 특징 중, 해당 행 인덱스에 맞는 약물 특징 벡터 추출
            drug = XD[rows[pair_ind]]
            drugs.append(drug)

            ## 전체 단백질 특징 중, 해당 열 인덱스에 맞는 단백질 특징 벡터 추출
            target=XT[cols[pair_ind]]
            targets.append(target)

            affinity.append(Y[rows[pair_ind],cols[pair_ind]])

        drug_data = np.stack(drugs)
        target_data = np.stack(targets)
    elif state_value==1:
        for pair_ind in range(len(rows)):
            drug = XD[rows[pair_ind]]
            drugs.append(drug)

            target=XT[cols[pair_ind]]
            targets.append(target)

            affinity.append(Y[rows[pair_ind],cols[pair_ind]])
        drug_data = np.stack(drugs)
        target_data = np.stack(targets)
    else:
        print("Error of prepare_interaction_pairs")

    return drug_data, target_data, affinity

# def prepare_interaction_pairs(XD, XT, Y, rows, cols, state_value):
#     """최종 DTI 예측 모델의 데이터셋 준비(인덱스 기반 데이터 추출 + 준비)"""
#     ## XD: 전체 약물 특징 데이터
#     ## XT: 전체 단백질 특징 데이터
#     ## Y: 전체 약물-단백질 상호작용 레이블 행렬
#     ## rows, cols: 사용할 특정 약물-단백질 상호작용 쌍의 목록
#     ### 다른 함수들과 달리, XD와 XT를 모두 입력받아 데이터 쌍을 만들어 준다...
#     drugs = []
#     targets = []
#     targetscls = []
#     affinity = [] 
    
#     if state_value == 0:
#         for pair_ind in range(len(rows)):
#             drug = XD[rows[pair_ind]]
#             drugs.append(drug)

#             target = XT[cols[pair_ind]]
#             targets.append(target)

#             # 🔥 수정: 스칼라를 리스트로 감싸기
#             label_value = Y[rows[pair_ind], cols[pair_ind]]
#             affinity.append([label_value])  # 스칼라를 1차원 리스트로 변환

#         drug_data = np.stack(drugs)
#         target_data = np.stack(targets)
        
#     elif state_value == 1:
#         for pair_ind in range(len(rows)):
#             drug = XD[rows[pair_ind]]
#             drugs.append(drug)

#             target = XT[cols[pair_ind]]
#             targets.append(target)

#             # 🔥 수정: 여기도 동일하게
#             label_value = Y[rows[pair_ind], cols[pair_ind]]
#             affinity.append([label_value])  # 스칼라를 1차원 리스트로 변환
            
#         drug_data = np.stack(drugs)
#         target_data = np.stack(targets)
#     else:
#         print("Error of prepare_interaction_pairs")

#     return drug_data, target_data, affinity

def prepare_interaction_pairs_dis(XD, rows):
    """DDIS 예측에 활용될 입력 데이터 & 레이블 준비하기"""
    drugs = []
    affinity=[] 
    
    for pair_ind in range(len(rows)):
        drug = XD[rows[pair_ind]]
        drugs.append(drug)
        affinity.append(drug[300:].tolist())        ## 약물 고유의 특징 벡터(Mol2Vec)로 변환된 분자 구조
    drug_data = np.stack(drugs)

    return drug_data, affinity

def prepare_interaction_pairs_dse(XD, rows):
    """DSE 예측에 활용될 입력 데이터 & 레이블 준비하기"""
    drugs = []
    affinity=[] 
    
    for pair_ind in range(len(rows)):
        drug = XD[rows[pair_ind]]
        drugs.append(drug)
        affinity.append(drug[300:].tolist())

    drug_data = np.stack(drugs)


    return drug_data, affinity

def prepare_interaction_pairs_ddi(XD, rows):
    drugs = []
    affinity=[] 
    
    for pair_ind in range(len(rows)):
        drug = XD[rows[pair_ind]]
        drugs.append(drug)
        affinity.append(drug[300:].tolist())

    drug_data = np.stack(drugs)

    return drug_data, affinity

def prepare_interaction_pairs_pdis(XT, cols):
    targets = []
    affinity=[] 
    
    for pair_ind in range(len(cols)):
        target=XT[cols[pair_ind]]
        targets.append(target)
        affinity.append(target[100:].tolist())

    target_data = np.stack(targets)

    return target_data,  affinity

def DTI_prediction(FLAGS):
    dataset = DataSet(fpath = FLAGS.dataset_path)

    dvec, pvec, Y_DTI, Y_DDI, Y_DSIE, Y_DDIS, Y_PPI, Y_PSIM, Y_PDIS = dataset.load_vectors(FLAGS)
    # print(dvec)
    # print(Y_DDI)

     # 차원 확인 코드를 추가
    print(f"Y_DDIS shape: {np.asarray(Y_DDIS).shape}") 
    print(f"Y_PDIS shape: {np.asarray(Y_PDIS).shape}") 
    
    ## 약물 상호작용 데이터 형변환
    Y_DTI = np.asarray(Y_DTI)
    Y_DDI = np.asarray(Y_DDI)
    Y_DSIE = np.asarray(Y_DSIE)
    Y_DDIS = np.asarray(Y_DDIS)

    dvec = np.asarray(dvec)
    ddivec = np.concatenate((dvec, Y_DDI), axis=1)      # 약물-약물 상호작용(DDI)
    disvec = np.concatenate((dvec, Y_DDIS), axis=1)     # 약물-질병 상호작용(DDIS)
    dsevec = np.concatenate((dvec, Y_DSIE), axis=1)     # 약물-부작용 상호작용(DSIE)
    
    ## 전체 약물 관련 이종 정보 모두 결합 후 dvec 생성 -> DTI 측정용
    dvec = np.concatenate((dvec, Y_DDI), axis=1)
    dvec = np.concatenate((dvec, Y_DSIE), axis=1)
    dvec = np.concatenate((dvec, Y_DDIS), axis=1)

    ## 단백질 상호작용 데이터 형변환
    Y_PPI = np.asarray(Y_PPI)
    Y_PSIM = np.asarray(Y_PSIM)
    Y_PDIS = np.asarray(Y_PDIS)

    pvec = np.asarray(pvec)
    pdisvec = np.concatenate((pvec, Y_PDIS), axis=1)    # 단백질-질병 상호작용(PDIS)

    ## 전체 단백질 관련 이종 정보 모두 결합 후 pvec 생성 -> DTI 측정용
    pvec = np.concatenate((pvec, Y_PPI), axis=1)        # 단백질-단백질 상호작용(PPI)
    pvec = np.concatenate((pvec, Y_PSIM), axis=1)       # 단백질 유사도(PSIM)
    pvec = np.concatenate((pvec, Y_PDIS), axis=1)       # 단백질-질병 상호작용(PDIS)

    ## 전체 약물 - 단백질 데이터셋 불러오기
    alldat = dataset.load_all_dataset(FLAGS)
    all_dat_list = alldat.tolist()
    row_index = []
    col_index = []

    ## 약물-표적 상호작용 쌍의 인덱스를 Drug(행)과 Target(열)으로 별도 저장한다!!
    for i in range(len(alldat)):
        tmp_ridx = all_dat_list[i][0]
        tmp_cidx = all_dat_list[i][1]
        row_index.extend([tmp_ridx])
        col_index.extend([tmp_cidx])
    
    label_row_inds, label_col_inds = row_index, col_index
    label_row_inds = np.asarray(label_row_inds)
    label_col_inds = np.asarray(label_col_inds)

    ## 교차 검증용 fold 인덱스 불러오기
    train_index, valid_index, test_index = dataset.load_folds(FLAGS)
    
    ## 10겹 교차 검증의 병렬 수행!!
    foldinds = 10
    print("🔥 Starting parallel 10-fold cross-validation on 4 GPUs...")
    all_predictions, all_losses = cross_validation_DTI_parallel(dvec, pvec, Y_DTI, ddivec, dsevec, disvec, pdisvec, label_row_inds, label_col_inds, train_index, valid_index, test_index, FLAGS)
    

    testperfs = []
    testloss= []

    avgperf = 0.

    for test_foldind in range(0, foldinds):
        foldperf = all_predictions[0][test_foldind]
        foldloss = all_losses[0][test_foldind]
        testperfs.append(foldperf)
        testloss.append(foldloss)
        avgperf += foldperf

    avgperf = avgperf / len(test_index)
    avgloss = np.mean(testloss)
    teststd = np.std(testperfs)

    logging("DTI: test Performance AUC", FLAGS)
    logging(testperfs, FLAGS)
    logging("DTI: test Performance BCE", FLAGS)
    logging(testloss, FLAGS)


if __name__=="__main__":
    # 멀티프로세싱을 위한 설정
    mp.set_start_method('spawn', force=True)
    
    FLAGS = argparser()
    FLAGS.output_path = "unseen_DPall_"+FLAGS.output_path + str(time.time()) + "/"

    if not os.path.exists(FLAGS.output_path):
        os.makedirs(FLAGS.output_path)

    print("🚀 HIDTI Parallel Training Started!")
    print(f"📁 Output directory: {FLAGS.output_path}")
    print(f"🎯 Using 4 GPUs for parallel fold processing")
    
    DTI_prediction(FLAGS)
    
    print("✅ Training completed successfully!")


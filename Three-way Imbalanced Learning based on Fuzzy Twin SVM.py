#!/usr/bin/env python
# coding: utf-8

# In[22]:


import numpy as np
from numpy import linalg
import pandas as pd
from pandas import DataFrame
import random
import cvxopt
import cvxopt.solvers
from cvxopt import matrix
from cvxopt import matrix as cvxopt_matrix
from cvxopt import solvers as cvxopt_solvers
import math 
from sklearn import preprocessing
from sklearn import model_selection
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from sklearn import svm
from sklearn.model_selection import StratifiedKFold
from collections import Counter
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler
from imblearn.over_sampling import SMOTE, ADASYN
import time
from tqdm import tqdm, trange
import matplotlib.pyplot as plt
import warnings
import pickle
warnings.filterwarnings("ignore")

def data_pre(dataname):
    dataset = pd.read_csv('../data/'+dataname, header=None)
    features = dataset.columns[0:-1]
    label = dataset.columns[-1]
    X = dataset[features]
    Y = dataset[label]
    X_train, X_test, Y_train, Y_test = model_selection.train_test_split(X, Y, test_size=0.3, random_state=10, shuffle=True)
    return dataset, features, label, X_train, X_test, Y_train, Y_test 
def kernel(ktype, x, y, para):
    if ktype == 1:
        return np.dot(x, y)
    elif ktype == 2:
        return pow(np.dot(x, y) + 1, para)
    elif ktype == 3:
        return np.exp((-linalg.norm(x-y)**2) / (2 * (para ** 2)))
    elif ktype == 4:
        return np.exp((-linalg.norm(x-y)) / para)
def gm(Y_Predicted, Y_test):
    test_min = 0
    test_max = 0
    pred_min = 0
    pred_max = 0
    Y_test = np.array(Y_test)
    for i in range(len(Y_test)):
        if(Y_test[i] == 1):
            test_min = test_min + 1
        else:
            test_max = test_max + 1
    for i in range(len(Y_test)):
        if(Y_Predicted[i] == 1 and Y_Predicted[i] == Y_test[i]):
            pred_min = pred_min + 1
        elif(Y_Predicted[i] == -1 and Y_Predicted[i] == Y_test[i]):
            pred_max = pred_max + 1
    se = pred_min/test_min
    sp = pred_max/test_max
    gm = math.sqrt(se*sp)
    return gm

###########################主函数########################################
class fuzzy_membership():
    def __init__(self, k, ktype, kernel_para, minmax_sigma, classic_sigma):
        self.k = k
        self.ktype = ktype
        self.kernel_para = kernel_para
        self.minmax_sigma = minmax_sigma
        self.classic_sigma = classic_sigma
    def entropy(self, X_train, Y_train):
        X_train = np.array(X_train)
        Y_train = np.array(Y_train)
        nums = len(X_train)
        list_dis = []
        for inx in range(nums):
            distances = np.linalg.norm(X_train[inx] - X_train, ord=2, axis=1, keepdims=False)
            sort_distances = distances.argsort()
            list_dis.append(sort_distances)
        list_entropy = []
        for i in range(nums):
            nearest_neighbor_ids = list_dis[i][1:int(self.k+1)]
            list_nearest_neighbor_ids = list(nearest_neighbor_ids)
            classCount = {Y_train[i]:0}
            for j in list_nearest_neighbor_ids:
                if Y_train[i] == Y_train[j]:
                    classCount[Y_train[i]] = classCount.get(Y_train[i],0) + 1
            nums = list(tuple(classCount.values()))
            a = nums[0] / self.k
            b = (self.k-nums[0]) / self.k
            if b == 0:
                density = 1 
            elif a == 0:
                density = 0.01
            else:
                density = 1 - (- a * math.log2(a) - b * math.log2(b))
            alpha = self.k/(self.k+1)
            beta = 1/(self.k+1)
            if density >= alpha:
                twdensity = 1
            elif density <= beta:
                twdensity = 0.1
            elif density > beta and density < alpha and a < 0.5:
                twdensity = (self.k * a * density)/(self.k - 1)
            elif density > beta and density < alpha and a >= 0.5:
                twdensity = (a * density)/(self.k - 1)
            list_entropy.append(twdensity)
        entropy_train = pd.DataFrame(X_train)
        entropy_train['entropy'] = list_entropy 
        return entropy_train
    def cka(self, X_train, Y_train):
        X_train = np.array(X_train)
        Y_train = np.array(Y_train)
        nums = len(X_train)
        center_mat = np.identity(nums) - ((np.ones((1,nums)).T * np.ones((1,nums))) / nums)
        k_mat = np.zeros((nums, nums))
        for i in range(nums):
            for j in range(nums):
                k_mat[i][j] = kernel(self.ktype, X_train[i], X_train[j], self.kernel_para)
        k_center_mat = np.dot(np.dot(center_mat, k_mat), center_mat) 
        list_dis = []
        for inx in range(nums):
            distances = np.linalg.norm(X_train[inx] - X_train, ord=2, axis=1, keepdims=False)
            sort_distances = distances.argsort()
            list_dis.append(sort_distances)
        list_cka = []
        for i in range(nums):
            nearest_neighbor_ids = list_dis[i][1:int(self.k+1)]
            list_nearest_neighbor_ids = list(nearest_neighbor_ids)
            for j in list_nearest_neighbor_ids:
                cka_same = 0
                cka_difference = 0
                if Y_train[i] == Y_train[j]:
                    cka_same += k_center_mat[i][j]
                else:
                    cka_difference += k_center_mat[i][j]
                data_cka = cka_same - cka_difference
            list_cka.append(data_cka)
        list_cka = np.array(list_cka)
        list_cka = np.array(list_cka)
        data_min = np.min(list_cka) 
        data_max = np.max(list_cka)
        for i in range(len(list_cka)):
            list_cka[i] = (list_cka[i] - data_min)/(data_max - data_min + self.minmax_sigma) 
        cka_train = pd.DataFrame(X_train)
        cka_train['cka'] = list_cka
        return cka_train
    def entropy_cka(self, X_train, Y_train):
        entropy_train = fuzzy_membership.entropy(self, X_train, Y_train)
        cka_train = fuzzy_membership.cka(self, X_train, Y_train)
        X_train = np.array(X_train)
        data_entropy = np.array(entropy_train[entropy_train.columns[-1]])
        data_cka = np.array(cka_train[cka_train.columns[-1]])
        data_entropy_cka = data_entropy * data_cka
        data_min = np.min(data_entropy_cka) 
        data_max = np.max(data_entropy_cka)
        for i in range(len(data_entropy_cka)):
            data_entropy_cka[i] = (data_entropy_cka[i] - data_min)/(data_max - data_min + self.minmax_sigma)
        Y_train = np.array(Y_train)
        if list(Y_train).count(-1) <= list(Y_train).count(1):
            for i in range(len(Y_train)):
                if Y_train[i] == -1:
                    data_entropy_cka[i] = 1
        else:
            for i in range(len(Y_train)):
                if Y_train[i] == 1:
                    data_entropy_cka[i] = 1
        entropy_cka_train = pd.DataFrame(X_train)
        entropy_cka_train['entropy_cka'] = data_entropy_cka
        return entropy_cka_train
class fuzzytwinsvm():
    def __init__(self, ftnltype, C1, C2, C3, C4, ktype, kernel_para):
        self.ftnltype = ftnltype
        self.C1 = C1
        self.C2 = C2
        self.C3 = C3
        self.C4 = C4
        self.ktype = ktype
        self.kernel_para = kernel_para  
    def fit(self, X_train, X_train_fuzzy, Y_train):
        X_train_fuzzy.index = X_train.index
        train = pd.concat([X_train_fuzzy, Y_train], axis=1)
        fea = train.columns[0:-2]
        fuzzy = train.columns[-2]
        lab = train.columns[-1]
        A = train[train[lab] == 1]
        B = train[train[lab] == -1]
        A_train = A[fea]
        B_train = B[fea]
        S1 = np.array(A[fuzzy])
        S2 = np.array(B[fuzzy])
        S1 = np.expand_dims(S1, axis=1)
        S2 = np.expand_dims(S2, axis=1)
        if self.ftnltype == 1:
            H1 = np.hstack((np.array(A_train), np.ones((A.shape[0], 1))))
            G2 = np.hstack((np.array(B_train), np.ones((B.shape[0], 1))))
            HtH = np.dot(H1.T, H1)
            HtHCI = HtH + self.C1 * (np.identity(HtH.shape[0]))
            HtHCIGt = np.linalg.solve(HtHCI, G2.T)
            GHtHCIGt = np.dot(G2, HtHCIGt)
            P = matrix(GHtHCIGt, tc='d')
            e2 = B_train.shape[0]
            e2t = -np.ones((e2, 1))
            q = matrix(e2t, tc='d')
            tranG = np.vstack((-np.identity(e2), np.identity(e2)))
            G = matrix(tranG, tc='d')
            midh = self.C2 * np.ones((e2, 1))
            tranh = np.vstack((np.zeros((e2, 1)), (S2 * midh)))
            h = matrix(tranh, tc='d')
            cvxopt.solvers.options['show_progress'] = False
            solution = cvxopt.solvers.qp(P, q, G, h)
            alpha1 = np.ravel(solution['x'])
            u1 = -np.dot(HtHCIGt, alpha1)
            w1 = u1[:len(u1)-1]
            b1 = u1[len(u1)-1]
            GtG = np.dot(G2.T, G2)
            GtGCI = GtG + self.C3 * (np.identity(GtG.shape[0]))
            GtGCIHt = np.linalg.solve(GtGCI, H1.T)
            HGtGCIHt = np.dot(H1, GtGCIHt)
            P = matrix(HGtGCIHt, tc='d')
            e1 = A_train.shape[0]
            e1t = -np.ones((e1, 1))
            q = matrix(e1t, tc='d')
            tranG = np.vstack((-np.identity(e1), np.identity(e1)))
            G = matrix(tranG, tc='d')
            midh = self.C4 * np.ones((e1, 1))
            tranh = np.vstack((np.zeros((e1, 1)), (S1 * midh))) 
            h = matrix(tranh, tc='d')
            solution = cvxopt.solvers.qp(P, q, G, h)
            alpha2 = np.ravel(solution['x'])
            u2 = -np.dot(GtGCIHt, alpha2)
            w2 = u2[:len(u2)-1]
            b2 = u2[len(u2)-1]
        elif self.ftnltype == 2:
            X = np.array(X_train)
            H1 = np.array(A_train)
            G2 = np.array(B_train)
            H1SX = np.zeros((H1.shape[0], X.shape[0]))
            for i in range(len(H1)):
                for j in range(len(X)):
                    H1SX[i][j] = kernel(self.ktype, H1[i], X[j], self.kernel_para)
            G2SX = np.zeros((G2.shape[0], X.shape[0]))
            for i in range(len(G2)):
                for j in range(len(X)):
                    G2SX[i][j] = kernel(self.ktype, G2[i], X[j], self.kernel_para)
            H1S = np.hstack((H1SX, np.ones((A.shape[0], 1))))
            G2S = np.hstack((G2SX, np.ones((B.shape[0], 1))))
            HtH = np.dot(H1S.T, H1S) 
            HtHCI = HtH + self.C1 * (np.identity(HtH.shape[0]))
            HtHCIGt = np.linalg.solve(HtHCI, G2S.T)
            GHtHCIGt = np.dot(G2S, HtHCIGt)
            P = matrix(GHtHCIGt, tc='d')
            e2 = B_train.shape[0]
            e2t = -np.ones((e2, 1))
            q = matrix(e2t, tc='d')
            tranG = np.vstack((-np.identity(e2), np.identity(e2)))
            G = matrix(tranG, tc='d')
            midh = self.C2 * np.ones((e2, 1))
            tranh = np.vstack((np.zeros((e2, 1)), (S2 * midh)))
            h = matrix(tranh, tc='d')
            cvxopt.solvers.options['show_progress'] = False
            solution = cvxopt.solvers.qp(P, q, G, h)
            alpha1 = np.ravel(solution['x'])
            u1 = -np.dot(HtHCIGt, alpha1)
            w1 = u1[:len(u1)-1]
            b1 = u1[len(u1)-1]
            GtG = np.dot(G2S.T, G2S)
            GtGCI = GtG + self.C3 * (np.identity(GtG.shape[0]))
            GtGCIHt = np.linalg.solve(GtGCI, H1S.T)
            HGtGCIHt = np.dot(H1S, GtGCIHt)
            P = matrix(HGtGCIHt, tc='d')
            e1 = A_train.shape[0]
            e1t = -np.ones((e1, 1))
            q = matrix(e1t, tc='d')
            tranG = np.vstack((-np.identity(e1), np.identity(e1)))
            G = matrix(tranG, tc='d')
            midh = self.C2 * np.ones((e1, 1))
            tranh = np.vstack((np.zeros((e1, 1)), (S1 * midh)))
            h = matrix(tranh, tc='d')
            cvxopt.solvers.options['show_progress'] = False
            solution = cvxopt.solvers.qp(P, q, G, h)
            alpha2 = np.ravel(solution['x'])
            u2 = -np.dot(GtGCIHt, alpha2)
            w2 = u2[:len(u2)-1]
            b2 = u2[len(u2)-1]
        self.plane1_w = w1 
        self.plane1_b = b1
        self.plane2_w = w2
        self.plane2_b = b2
    def predict(self, X_train, X_test):
        X_train = np.array(X_train)
        X_test = np.array(X_test)
        if self.ftnltype == 1:
            Y1 = np.zeros(X_test.shape[0])
            Y2 = np.zeros(X_test.shape[0])
            for i in range(len(X_test)):
                Y1[i] = np.dot(X_test[i], self.plane1_w) + self.plane1_b
                Y2[i] = np.dot(X_test[i], self.plane2_w) + self.plane2_b  
        elif self.ftnltype == 2:
            S = np.zeros((X_test.shape[0], X_train.shape[0]))
            for i in range(len(X_test)):
                for j in range(len(X_train)):
                    S[i][j] = kernel(self.ktype, X_test[i], X_train[j], self.kernel_para)
            Y1 = np.zeros(X_test.shape[0])
            Y2 = np.zeros(X_test.shape[0])
            for i in range(len(X_test)):
                Y1[i] = np.dot(S[i], self.plane1_w) + self.plane1_b
                Y2[i] = np.dot(S[i], self.plane2_w) + self.plane2_b
        Y_Predict = np.zeros((X_test.shape[0],1))
        for i in range(len(Y1)):
            if abs(Y1[i]) <= abs(Y2[i]):
                Y_Predict[i][0] = 1
            else:
                Y_Predict[i][0] = -1
        Y_Predicted = list(Y_Predict.transpose()[0])
        return Y_Predicted
    def distance(self, X_train, X_test):
        X_train = np.array(X_train)
        X_test = np.array(X_test)
        if self.ftnltype == 1:
            Y1 = np.zeros(X_test.shape[0])
            Y2 = np.zeros(X_test.shape[0])
            for i in range(len(X_test)):
                Y1[i] = np.dot(X_test[i], self.plane1_w) + self.plane1_b
                Y2[i] = np.dot(X_test[i], self.plane2_w) + self.plane2_b 
        elif self.ftnltype == 2:
            S = np.zeros((X_test.shape[0], X_train.shape[0]))
            for i in range(len(X_test)):
                for j in range(len(X_train)):
                    S[i][j] = kernel(self.ktype, X_test[i], X_train[j], self.kernel_para)
            Y1 = np.zeros(X_test.shape[0])
            Y2 = np.zeros(X_test.shape[0])
            for i in range(len(X_test)):
                Y1[i] = np.dot(S[i], self.plane1_w) + self.plane1_b
                Y2[i] = np.dot(S[i], self.plane2_w) + self.plane2_b
        Y_distance = np.zeros((X_test.shape[0],1))
        for i in range(len(Y1)):
            if abs(Y1[i]) <= abs(Y2[i]):
                Y_distance[i][0] = Y1[i] / np.linalg.norm(self.plane1_w)
            else:
                Y_distance[i][0] = Y2[i] / np.linalg.norm(self.plane2_w)
        Y_distance = list(Y_distance.transpose()[0])     
        return Y_distance
############数据集测试##########
if __name__ == "__main__":
    dataname = "glass.csv"
    dataset, features, label, X_train, X_test, Y_train, Y_test  = data_pre(dataname)
    fmlf = fuzzy_membership(k=9, ktype=3, kernel_para=100, minmax_sigma=0.00001, classic_sigma=0.01)
    fmlf_entropy_cka = fmlf.entropy_cka(X_train, Y_train)
    ftlf = fuzzytwinsvm(ftnltype = 1, C1 = 3.5, C2 = 1, C3 = 3.5, C4 = 1, ktype = 3, kernel_para = 0.01)
    ftlf.fit(X_train, fmlf_entropy_cka, Y_train)
    ftlf_predict = ftlf.predict(X_train, X_test)
    ftlf_gm = gm(ftlf_predict, Y_test)
    print("GM", ftlf_gm)


#coding:utf8
import os


def load_data(path):
    '''
    读取原始语料数据
    :param path: 文件路径
    :return: 句子列表，如['he is a boy.', 'she is a girl']
    '''
    #*********Begin*********#
    with open('data.txt', 'r') as f:
        raw_data = f.readlines()
    return raw_data.split('\n')
    #*********End*********#
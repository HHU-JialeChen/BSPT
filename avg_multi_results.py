import json
import csv
import os

def get_results_acc(file):
    with open(file) as f:
        data = json.load(f)
    d = {}
    for k, v in data['Acc'].items():
        if len(k.split('/')) == 3:
            d[k] = v
    return {k: v * 100 for k, v in zip(range(len(d)), d.values())}
    
def get_avg_acc(file):
    with open(file) as f:
        data = json.load(f)
    for k, v in data['Acc'].items():
        if k == "AvgAcc":
            return v
    
    
def get_results_acc_cls(file):
    with open(file) as f:
        data = json.load(f)
    d = {}
    for k, v in data['acc_cls'].items():
        if len(k.split('/')) == 3:
            d[k] = v
    return {k: v * 100 for k, v in zip(range(len(d)), d.values())}
    
def get_avg_acc_cls(file):
    with open(file) as f:
        data = json.load(f)
    for k, v in data['acc_cls'].items():
        if k == "AvgAcc":
            return v
    
def get_results_acc_cls_all(file):
    with open(file) as f:
        data = json.load(f)
    d = {}
    for k, v in data['acc_cls_all'].items():
        if len(k.split('/')) == 3:
            d[k] = v
    return {k: v * 100 for k, v in zip(range(len(d)), d.values())}
    
def get_avg_acc_cls_all(file):
    with open(file) as f:
        data = json.load(f)
    for k, v in data['acc_cls_all'].items():
        if k == "AvgAcc":
            return v

def get_results_forget(file):
    with open(file) as f:
        data = json.load(f)
    d = {}
    for k, v in data['Forgetting'].items():
        if len(k.split('/')) == 3:
            d[k] = v
    return {k: v * 100 for k, v in zip(range(len(d)), d.values())}

def get_avg_forget(file):
    with open(file) as f:
        data = json.load(f)
    for k, v in data['Forgetting'].items():
        if k == "AvgForgetting":
            return v

#folder_path = "/home/user/cjl/CIFSL/cpe-clip-main/results/cifar100/ori/"
def save_avg_results(folder_path):
    
    json_files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
    
    temps = []
    temps_forget = []
    temps_cls = []
    temps_cls_all = []
    
    avg_accs = []
    avg_acc_clss = []
    avg_acc_clss_all = []
    avg_forgets = []
    
    for json_file in json_files:
        file_path = os.path.join(folder_path, json_file)
        results = get_results_acc(file_path)
        results = list(results.values())
        temps.append(results)
        
        avg_acc = get_avg_acc(file_path)
        avg_accs.append(avg_acc)
        
        results_cls = get_results_acc_cls(file_path)
        results_cls = list(results_cls.values())
        temps_cls.append(results_cls)
        
        avg_acc_cls = get_avg_acc_cls(file_path)
        avg_acc_clss.append(avg_acc_cls)
        
        results_cls_all = get_results_acc_cls_all(file_path)
        results_cls_all = list(results_cls_all.values())
        temps_cls_all.append(results_cls_all)
        
        avg_acc_cls_all = get_avg_acc_cls_all(file_path)
        avg_acc_clss_all.append(avg_acc_cls_all)
        
        results_for = get_results_forget(file_path)
        results_for = list(results_for.values())
        temps_forget.append(results_for)
        
        avg_forget = get_avg_forget(file_path)
        avg_forgets.append(avg_forget)
        
        
    
    column_means = []
    for col in range(len(temps[0])):
        col_sum = 0
        for row in temps:
            col_sum += row[col]
        column_means.append(col_sum / len(temps))
        
    column_means_for = []
    for col in range(len(temps_forget[0])):
        col_sum = 0
        for row in temps_forget:
            col_sum += row[col]
        column_means_for.append(col_sum / len(temps_forget))
        
    column_means_acc_cls = []
    for col in range(len(temps_cls[0])):
        col_sum = 0
        for row in temps_cls:
            col_sum += row[col]
        column_means_acc_cls.append(col_sum / len(temps_cls))
        
    column_means_acc_cls_all = []
    for col in range(len(temps_cls_all[0])):
        col_sum = 0
        for row in temps_cls_all:
            col_sum += row[col]
        column_means_acc_cls_all.append(col_sum / len(temps_cls_all))
    
    output_file = os.path.join(folder_path, "avg_result.txt")
    
    with open(output_file, 'w') as txtfile:
        txtfile.write("ACC:" + '\n')
        for row in temps:
            formatted_row = '\t'.join(['{:.2f}'.format(val) for val in row])
            txtfile.write(formatted_row + '\n')
        formatted_mean = '\t'.join(['{:.2f}'.format(val) for val in column_means])
        txtfile.write(formatted_mean + '\n')
        txtfile.write("AvgACC:"+'\t'.join(['{:.2f}'.format(val*100) for val in avg_accs]) + '\n\n')
        
        txtfile.write("ACC_cls:" + '\n')
        for row in temps_cls:
            formatted_row = '\t'.join(['{:.2f}'.format(val) for val in row])
            txtfile.write(formatted_row + '\n')
        formatted_mean = '\t'.join(['{:.2f}'.format(val) for val in column_means_acc_cls])
        txtfile.write(formatted_mean + '\n')
        txtfile.write("AvgACC_cls:"+'\t'.join(['{:.2f}'.format(val*100) for val in avg_acc_clss]) + '\n\n')
        
        txtfile.write("ACC_cls_all:" + '\n')
        for row in temps_cls_all:
            formatted_row = '\t'.join(['{:.2f}'.format(val) for val in row])
            txtfile.write(formatted_row + '\n')
        formatted_mean = '\t'.join(['{:.2f}'.format(val) for val in column_means_acc_cls_all])
        txtfile.write(formatted_mean + '\n')
        txtfile.write("AvgACC_cls_all:"+'\t'.join(['{:.2f}'.format(val*100) for val in avg_acc_clss_all]) + '\n\n')
        
        txtfile.write("Forget:" + '\n')
        for row in temps_forget:
            formatted_row = '\t'.join(['{:.2f}'.format(val) for val in row])
            txtfile.write(formatted_row + '\n')
        formatted_mean = '\t'.join(['{:.2f}'.format(val) for val in column_means_for])
        txtfile.write(formatted_mean + '\n')
        txtfile.write("AvgForget:"+'\t'.join(['{:.2f}'.format(val*100) for val in avg_forgets]) + '\n\n')
    
    #print("avg_acc:", column_means)
    #print("avg_forget",column_means_for)
save_avg_results("/home/user/cjl/CIFSL/my-cpe-global-classifier2/results/miniimagenet/test-512-20-prompt-cls-memory-sim-base-e20-new-e15-train_allpoto-3loss-right-all-text/")
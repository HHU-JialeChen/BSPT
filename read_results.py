import json

def get_results(file):
    with open(file) as f:
        data = json.load(f)
    d = {}
    for k, v in data['Acc'].items():
        if len(k.split('/'))==3:
            d[k] = v
    return {k:v*100 for k,v in zip(range(len(d)), d.values())}
    
    
filename = "/home/user/cjl/CIFSL/cpe-clip-main/results/miniimagenet/ori/temp_model_miniimagenet_Lg2_Dg12_TRMreplace_VRMaccumulate_run5.json"
print(get_results(filename))

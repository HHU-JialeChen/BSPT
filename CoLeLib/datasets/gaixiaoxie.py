import json
import os

def convert_json_keys_to_lowercase(input_path, output_path=None):

    if output_path is None:
        output_path = input_path
    
    try:

        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        def convert_keys(obj):
            if isinstance(obj, dict):
                return {k.lower(): convert_keys(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_keys(item) for item in obj]
            else:
                return obj
        
        converted_data = convert_keys(data)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(converted_data, f, ensure_ascii=False, indent=2)
        
        print(f"ok: {output_path}")
    
    except FileNotFoundError:
        print(f"no {input_path}")
    except json.JSONDecodeError:
        print(f"no {input_path} ")
    except Exception as e:
        print(f"no {str(e)}")

if __name__ == "__main__":

    input_json_path = os.path.join('./cub200_description.json')
    

    output_json_path = None  

    convert_json_keys_to_lowercase(input_json_path, output_json_path)
    
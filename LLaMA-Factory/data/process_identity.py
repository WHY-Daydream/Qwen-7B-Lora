import json
import yaml
from jinja2 import Template
from pathlib import Path


def load_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def main(identity_file: str, variables_file: str, output_file: str):
    # 读取 identity.json 模板
    template_content = load_file(identity_file)
    template = Template(template_content)

    # 读取 variables.yaml
    with open(variables_file, "r", encoding="utf-8") as f:
        variables_data = yaml.safe_load(f)

    all_samples = []
    # 遍历 identities 列表，渲染多份数据
    for vars in variables_data.get("identities", []):
        rendered = template.render(**vars)
        data = json.loads(rendered)   # 转为 Python 对象
        all_samples.extend(data)      # 累加到总数据

    # 输出最终 JSON 文件
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_samples, f, ensure_ascii=False, indent=2)
    print(f"✅ 生成完成: {output_file}, 共 {len(all_samples)} 条样本")


if __name__ == "__main__":
    identity_file = "identity.json"         # 模板文件
    variables_file = "variables.yaml"       # 变量配置
    output_file = "daydream_identity.json"  # 输出文件
    main(identity_file, variables_file, output_file)

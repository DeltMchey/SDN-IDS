# ai_engine.py
from collections.abc import Mapping

from flask import Flask, jsonify, request
import joblib
import requests

from icmp_sessions import build_narrow_drop_match

app = Flask(__name__)

print("正在加载LightGBM模型与特征列...")
model = joblib.load('lgbm_model.pkl')
expected_columns = joblib.load('expected_columns.pkl')

# Ryu控制器的北向REST API地址
RYU_REST_API = "http://127.0.0.1:8080/stats/flowentry/add"


def _extract_json_payload():
    get_json = getattr(request, "get_json", None)
    if callable(get_json):
        try:
            return get_json(silent=True)
        except Exception:
            return None
    return getattr(request, "json", None)


def _extract_prediction_int(prediction_array):
    if isinstance(prediction_array, (list, tuple)) or (
        hasattr(prediction_array, "ndim") and prediction_array.ndim > 0
    ):
        pred_raw = prediction_array[0]
    else:
        pred_raw = prediction_array
    return int(pred_raw)


@app.route('/detect', methods=['POST'])
def detect_and_intercept():
    data = _extract_json_payload()
    if not isinstance(data, Mapping):
        return jsonify({"status": "error", "message": "Request body must be a JSON object"}), 400

    features = data.get('features')
    match_info = data.get('match')
    dpid = data.get('dpid')

    if not isinstance(features, Mapping):
        return jsonify({"status": "error", "message": "'features' must be a JSON object"}), 400
    if not isinstance(match_info, Mapping):
        return jsonify({"status": "error", "message": "'match' must be a JSON object"}), 400

    # 1. 构建特征向量进行推理
    features_list = [features.get(col, 0) for col in expected_columns]

    # 提取模型预测结果，并转换为原生 int 类型
    prediction_array = model.predict([features_list])
    pred_value = _extract_prediction_int(prediction_array)

    # 2. 如果判断为异常流量，调用Ryu API下发窄匹配拦截规则
    if pred_value == 1:
        attacker_ip = match_info.get('ipv4_src')
        attacker_mac = match_info.get('eth_src', '未知来源')
        attacker_id = attacker_ip if attacker_ip else f"MAC {attacker_mac}"

        print(f"[警告] 检测到恶意流量! 攻击源: {attacker_id}，正在校验窄匹配阻断规则...")

        # ADR-011：严格按发起者方向、协议及 ICMP type/code 窄匹配，绝不回退宽匹配。
        block_match = build_narrow_drop_match(match_info)
        if block_match is None:
            print(f"[警告] {attacker_id} 的流匹配缺少有效方向/协议或 ICMP type/code 字段，已跳过下发 Ryu 阻断流表。")
            return jsonify({"status": "success", "prediction": pred_value})

        block_rule = {
            "dpid": dpid,
            "table_id": 0,
            "priority": 40000,
            "hard_timeout": 60,
            "match": block_match,
            "actions": [],  # 空动作代表 Drop
        }

        try:
            res = requests.post(RYU_REST_API, json=block_rule, timeout=2)
            if res.status_code == 200:
                print(f"[{attacker_id}] 拦截流表下发成功！目标已被断网。")
        except Exception as e:
            print(f"调用Ryu API失败: {e}")

    return jsonify({"status": "success", "prediction": pred_value})


if __name__ == '__main__':
    # 启动AI引擎，监听5000端口
    app.run(host='0.0.0.0', port=5000)

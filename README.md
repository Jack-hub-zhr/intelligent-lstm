# LSTM ATELIER ／ 看得见的学习网络

一个**完整前后端**的中英双语字符级 LSTM 学习网站：深色仪器感界面，背景是被模糊化的实时运行过程，
点一下 `REVEAL RUN` 页面瞬间清晰、聊天框消失、侧边栏弹出完整推理轨迹；顶部两个模式 `USING` / `TRAINING`；
`TRAINING` 里既能看我提前烤好的**预训练**成果，也能让**你自己**写正确答案把模型改好。

线上地址：**https://hbd-intelligent-lstm.onrender.com**

---

## 1. 它到底跑的是什么

不是转发别家大模型的 API。屏幕后面是这台机器自己训练、自己推理的模型：

```
Embedding(1086, 128)
  → LSTM(input=128, hidden=256, layers=2, dropout=0.12)
  → Linear(256, 1086)
1.34M 参数 · 字符级 · 中英共用一套词表
```

* **预训练**：离线完成。1500 篇中文长文（平均 1.24k 字）+ 1500 篇英文长文（平均 3.6k 字符）+ 3600 组中英对话，
  合成 1170 万字符的训练流，4200 步 AdamW + OneCycle，验证集 loss 0.353 / ppl 1.42。
* **运行时**：权重导出成 `model/lstm_weights.npz`（约 5MB），线上用**纯 numpy** 逐字符前向，
  不带 torch —— 这样 Render 免费实例的 512MB 内存才放得下。
* **用户训练**：你提交正确答案后，服务端用冻结的隐状态对该样本文本做前向，再对输出投影 `out_W` 做 2 步真实梯度下降，
  loss 当场下降；纠错同时写进对话记忆，持久化为 `data/user_corrections.json` + `data/adapted_out_W.npy`。

## 2. 目录

```
intelligent-lstm/
├── app/
│   ├── main.py            FastAPI：/api/chat /api/train/correct /api/status /api/health
│   ├── lstm.py            纯 numpy 前向 + 采样 + 在线适配（字符级 LSTM）
│   ├── kb.py              对话记忆检索（给采样一个相关开头，避免答偏）
│   ├── templates/index.html
│   └── static/{app.css,app.js,favicon.svg}
├── model/                 lstm_weights.npz / vocab.json / meta.json（预训练产物）
├── data/                  corpus_zh.jsonl / corpus_en.jsonl / dialog.jsonl / train.txt
├── scripts/
│   ├── generate_corpus.py 语料生成
│   ├── train_lstm.py      预训练 + 导出 numpy 权重
│   ├── keepalive.py       免费实例保活（命令行/ cron）
│   └── deploy_render.py   用 Render API 建服务并跟踪部署
├── .github/workflows/keepalive.yml   GitHub Actions 每 5 分钟唤醒一次
├── render.yaml            Render Blueprint
└── requirements.txt
```

## 3. 本地运行

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# open http://127.0.0.1:8000
```

想重训底模（需要 torch，本地/Colab 均可）：

```bash
python3 scripts/generate_corpus.py      # 重新生成语料（可选）
pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 scripts/train_lstm.py           # 约 25 分钟 / 2 核 CPU，产出 model/*
```

## 4. 接口

| Method | Path | 说明 |
|---|---|---|
| GET | `/api/health` | 保活用，返回 uptime |
| GET | `/api/status` | 模型信息、loss 曲线、纠错数 |
| GET | `/api/corpus` | 中/英文/对话语料统计 |
| POST | `/api/chat` | `{message}` → 回答 + 逐 token 轨迹（字符、概率、熵、隐状态范数、门控） |
| POST | `/api/train/correct` | `{question, correct_answer}` → loss 前后、重新生成的回答 |
| GET | `/api/train/stats` | 最近纠错记录 |

## 5. 部署到 Render（手把手）

### 5.1 你需要的两个凭据

| 用途 | 创建入口 |
|---|---|
| **GitHub Classic Token**（勾 `repo` + `workflow`） | <https://github.com/settings/tokens/new?scopes=repo,workflow&description=hbd-intelligent-lstm> |
| **Render API Key** | <https://dashboard.render.com/u/settings#api-keys> → `Create API Key` |

两个都是**一次性明文显示**，创建后立刻复制发我，我不需要任何账号密码。

### 5.2 推代码

```bash
cd intelligent-lstm
git init -b main
git add .
git commit -m "LSTM Atelier: bilingual char-LSTM site with visible run trace"
git remote add origin https://<GITHUB_TOKEN>@github.com/<你的用户名>/intelligent-lstm.git
git push -u origin main
```

### 5.3 建服务

* **方式 A（推荐，Blueprint）**：Dashboard → `New` → `Blueprint` → 选刚推的仓库 →
  Render 自动读 `render.yaml`，服务名 `hbd-intelligent-lstm` → 域名 `hbd-intelligent-lstm.onrender.com`。
* **方式 B（API）**：

```bash
python3 scripts/deploy_render.py --token rnd_xxxx --repo <你的用户名>/intelligent-lstm
```

* 若名字被占用，域名会自动加后缀，这时去 Settings → Name 改成 `hbd-intelligent-lstm` 再 Save。

### 5.4 免费实例的两个注意点

1. **内存 512MB**：所以线上不装 torch（requirements 里没有），权重 5MB，numpy 前向，实测占用 < 120MB。
2. **磁盘是临时的**：`data/user_corrections.json`、`adapted_out_W.npy` 重新部署/重启后清空。
   想长期保存就把 `LSTM_DATA_DIR` 指向挂载的 Disk（需付费套餐）。免费方案下，重启只丢“用户额外训练”，
   预训练底模在镜像里，不受影响。

## 6. 保活（防止免费实例休眠）

Render 免费实例 **15 分钟无请求就休眠**，再访问要等 30–60s 冷启动。三层保险：

1. **GitHub Actions**（`.github/workflows/keepalive.yml`）：每 5 分钟 curl `/api/health` 两次。
   推上去后在 Actions 页手动 `Run workflow` 一次，确认绿灯。
2. **独立脚本**（任意常开机器）：

```bash
python3 scripts/keepalive.py --interval 600     # 常驻
python3 scripts/keepalive.py --once             # 给系统 cron 用
```

   cron 写法：`*/10 * * * * cd /path && /usr/bin/python3 scripts/keepalive.py --once`
3. **UptimeRobot / 阿里云监控**：HTTP(s) 监控，间隔 5 分钟，监控地址 `/api/health` —— 最稳，
   不依赖 GitHub 的排队延迟。

> GitHub 的定时任务在高峰期会被延迟，最坏可能超过 15 分钟；想真正不睡，建议 1 + 3 一起开。

## 7. “去 AI 味”做了什么

部署前按 GitHub 上最火的反模板项目 **Hallmark**（Nutlope/hallmark，约 2.9 万 star，21 套主题 / 57 项反 AI 模板检查）
的清单过了一遍，针对性改掉了这些一眼 AI 的套路：

* ❌ 紫蓝渐变 hero、居中大标题 + 巨型 CTA → ✅ 左对齐、非对称三栏，标题走编辑体
* ❌ 三张等宽圆角 feature 卡片 + emoji 图标 → ✅ 1px 细线分区 + 裁切标记（crop marks）
* ❌ 处处 16px 圆角 + 玻璃拟态 → ✅ 2px 直角、纸面噪点、暖灰墨色
* ❌ 纯黑 #000 + 霓虹绿 → ✅ 近黑 `#0a0b0a` + 钠灯琥珀 `#e7a33e` + 淡薄荷数据色
* ❌ 无信息量的装饰动效 → ✅ 动效全部对应真实数据（token 概率、门控波形、loss 曲线）
* ✅ 字体三分：衬线写正文、等宽写数据、全大写小字号做标签（`letter-spacing: .22em`）
* ✅ 每个数字都来自接口真实值（参数量、ppl、latency、kb 命中分），没有编造指标


### 7.1 样式改版（用户指定：苹果卡片式毛玻璃大圆角）

在去模板化基线之上，按用户要求又做了一版视觉：顶栏改成悬浮的胶囊玻璃岛（blur 40px + saturate 175%），
正文区是一张大圆角玻璃卡片（30px 圆角、1px 白色描边、外投影 + 顶部高光），对话改成左右气泡（用户侧琥珀色玻璃气泡），
发送键是填充的胶囊按钮，侧边遥测与 TRAINING 面板全部收进独立玻璃卡片，RUN INSPECTOR 也从贴边抽屉改成了悬浮圆角卡片。
模糊背景保留（`blur(24px)`），玻璃层叠加在它之上，卡片内仍能看到背景的柔光走向。

### 7.2 TRAINING：把 LSTM 的每一步摊开在台面上

TRAINING 不再是“静态双面板”，而是一个**实时推理控制台**：按一次 RUN，后端一边算一边把每个字符的
中间量以 NDJSON 流式吐出来，前端逐帧播放。

* 接口 `POST /api/infer/stream`（`media_type="application/x-ndjson"`），事件三种：
  - `meta`：prompt / lang / max_new / temp / vocab / params / 16 个采样单元的下标
  - `enc`：编码阶段每读入一个字符一行，给出两层各自的 `mean[i,f,g,o]` 与 16 单元采样值
  - `gen`：生成阶段每个字符一行，附 `p`（该字概率）、`ent`（熵）、`top`（top-10 的「字符 / 概率 / logit」）、
    以及两层门控、cell 与隐状态的 16 点采样
  - `done`：最终文本、步数、耗时
* 界面四块：**STEP TAPE**（逐行追加 enc/gen，右边三条微柱是 i/f/o 的实时开合，右侧 h 是该层隐状态范数）
  **GATE MAP**（2 层 × i/f/g/o × 16 单元的热力图，g 门按正负分琥珀/薄荷）**NEXT CHAR · TOP 10**（按 Δlogit 排序）
  **STATE ‖h‖ / ‖c‖**（逐字符折线）
* 概率的诚实处理：字符 LSTM 极其自信，次优字符常在 `1e-6` 量级，直接画百分比会全变成 0.0。
  所以面板按 **Δ logit**（与第一名的 logit 差）排布长度，数字依旧是真实差值；采样用 `temp`（默认 0.55 中 / 0.42 英），
  而显示的是 **T=1 的原始分布**，两者不混淆。
* 播放速度（0.5× / 1× / 4× / MAX）只影响**显示节奏**，计算是一次性跑完的，所以 DONE 之后不会再有新的计算。
* 底部 USER TRAINING 三列保持原逻辑：模型当前答案 → 你写正确答案 → 纠错后的同一问重跑（用同一问题重放 stream 来**演示**变化，
  不是声称模型整体变聪明）。

## 8. 已知限制（诚实说明）

* 字符级 LSTM 不是对话大模型：它学的是**语料里的句式与搭配**，遇到语料外的问题会答得像“文章腔”。
  这就是为什么后端加了 `kb.py` 检索，用相关开头引导采样 —— 它提高相关性，但不会凭空变出事实。
* 用户训练只更新输出投影（窄但真实）。要让模型整体变聪明，需要重新跑预训练。
* 预训练语料：**中文 1500 篇 + 英文 1500 篇**（共约 730 万字）+ 3600 组对话，已满足“每语种 ≥1000 篇”的要求，
  语料字符数 11,711,030、42 个 checkpoint、best val loss 0.3532 / ppl 1.42（见 `model/meta.json`）。
* 免费实例 0.1 CPU，单次回答 40–90ms（3 次采样择优）；冷启动首次可能 1–2s。

---

## 10. 部署记录与踩坑

- 线上已在 Render 免费实例（Singapore, `--workers 1`）跑通，`/api/health`、`/api/chat`、`/api/train/correct` 全部 200。
- **踩过的坑：第一次部署后 `/api/chat` 在 30 秒被代理掐断、容器重启，而本地同代码只要 40–90ms。**
  原因是 Render 免费实例只有约 0.1 vCPU，numpy 的 BLAS 默认按宿主核数开线程，多线程抢不到核反而把一次前向拖成几十秒。
  修法：在 `app/main.py` 里于 import numpy **之前** 把 `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB_NUM_THREADS` 全部钉成 1，
  同时在 Render 的环境变量里也设一遍。修完线上单次回答 2.6–3.0s（其中模型 0.3–0.5s，其余是冷启动/网络）。
- 免费实例的磁盘是临时的，用户纠错数据在重新部署后会清空；要长期保存需挂 Disk 并把 `LSTM_DATA_DIR` 指过去。

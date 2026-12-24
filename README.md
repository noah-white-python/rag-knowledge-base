# Tracebase · 数据集质检问答助手

**“有 5,904 条问答综合分达到 4 分，所以合成脚本有 5,904 条候选种子吗？”**

不能这样推断。[质量报告](https://github.com/noah-white-python/legal-sft-dataset/blob/39e4df9185e3aa178fc6af067fc36937fc0fb649/docs/README.md?plain=1#L18-L26)按复杂度、清晰度、信息量的均分统计，合成脚本只用问题复杂度筛选。Tracebase 帮数据集维护者核对这类容易混淆的统计口径，并回到源码或报告验证。

[下载后打开离线演示](demo/index.html) · [查看各题排名](demo/benchmark.json) · [实验记录与失败案例](docs/experiment.md) · [使用自己的文档](#使用自己的文档)

![本地 BGE 重排的浏览器实测画面](docs/preview.png)

## 一分钟体验

把仓库下载到本地，双击 **`demo/index.html`**。所有检索逻辑和资料都在这一个文件中。也可以单独下载这份 HTML 后打开。

1. 问「近似去重多删了多少条？」。点击 **[1]**，从笔记跳到报告，核对 19,896 → 19,385，差值为 511。
2. 问「合成的 998 条算进 19,332 条了吗？」。核对合成实验和原始数据构建的统计范围。
3. 在「检索评测」里选「无答案题」，试着调高拒答阈值，观察误拒了多少有依据的问题。点击题目可比较四种方法各自的前五条。

| 入口 | 实时执行的流程 | 使用条件 |
| --- | --- | --- |
| 直接打开 `demo/index.html` | 浏览器计算中文双字组 BM25，按词项覆盖度等规则筛选，摘录首条证据 | 无需安装或联网。打开 GitHub 来源需要网络 |
| `python demo/lab.py serve --open` | BGE 向量 + jieba BM25 → RRF → 交叉编码器重排 → 低分拒答或摘录 | 本地 Python 和两套模型，无需 API 密钥 |
| 在上条命令后加 `--generate` | 同上，放行后将问题与候选交给 DeepSeek 生成带编号回答 | 需要密钥和网络，可能计费 |
| `src/app.py` 或 `src/query.py` | 用自己的文档进行多轮问答，支持改写、纠错和回答核验 | 另建通用索引，生成需要密钥 |

「检索评测」展示 Python 实测快照。浏览器离线检索和 Python 用了不同的分词及模型，排名可能不同。滑块只模拟阈值变化，不会改动服务配置或原始数据。

## 本地复现

在仓库根目录使用 Python 3.12。以下命令适用于 Windows PowerShell，安装完成后可直接使用虚拟环境里的解释器。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo/lab.py serve --open
```

默认仅监听 `127.0.0.1:8765`。端口已被占用时加 `--port 8766`。第一次会下载 `BAAI/bge-small-zh-v1.5` 和 `BAAI/bge-reranker-base`。可在本地 `.env` 用 `RAG_EMBEDDING_MODEL` 和 `RAG_RERANKER_MODEL` 指向已下载的目录。运行时按 Ctrl+C 停止。

以下命令均在激活虚拟环境后运行。初次使用 `ask`、`serve` 或 `eval` 会自动建立独立演示索引。修改笔记或向量模型后先执行 `build`。

```powershell
.\.venv\Scripts\Activate.ps1
python demo/lab.py build
python demo/lab.py ask "综合分和复杂度都用 4 分作门槛，有什么区别？"
python demo/lab.py eval
python demo/pack.py
```

`eval` 重算 [benchmark.json](demo/benchmark.json)，不请求生成模型。`pack.py` 把界面、语料和评测快照打包为 HTML。语料或题目有变化时，旧评测不会被静默复用。要启用联网生成，先复制 `.env.example` 为 `.env` 并设置 `DEEPSEEK_API_KEY`，核对 `RAG_LLM_MODEL` 与账号可用模型。请勿上传密钥、索引和私有资料。

## 数据与实验

语料由 [legal-sft-dataset 固定版本](https://github.com/noah-white-python/legal-sft-dataset/tree/39e4df9185e3aa178fc6af067fc36937fc0fb649) 中 11 份公开文件整理成 [32 条中文证据](demo/records.json)。每条都带项目文件和行号，分为来源、清洗、评估、合成和发布五类。这里的 19,332 是上游构建报告中的样本数。演示索引只包含 32 条笔记，不包含原始法律问题及答复，也不提供法律意见。

[开发集](demo/cases.json) 包括 24 道有答案题、8 道无答案题。下表按预期证据 ID 计算拒答之前的检索结果。

| 方法 | Hit@1 | Hit@5 | MRR@5 |
| --- | ---: | ---: | ---: |
| BM25 | 18/24 | 22/24 | 0.819 |
| BGE 向量 | 21/24 | 24/24 | 0.925 |
| RRF 融合 | 21/24 | 24/24 | 0.910 |
| 融合 + BGE 重排 | **23/24** | **24/24** | **0.969** |

在这组题上，融合后的首位命中数与纯向量相同，重排又找对了两题。CPU 预热后，混合检索与重排的 P50 为 2.34 秒，P95 为 2.76 秒，不含生成。题目按语料设计，样本较少，不能据此推断线上准确率。

**当前最重要的限制是拒答。** 首条重排分低于 0.3 时拒答，拦下了 4/8 道无答案题，也误拒了 4/24 道有答案题。问「合成的 998 条里有多少劳动纠纷？」时，相关片段得分很高，却只给出总数，无法回答细分数量。[逐题结果和分析](docs/experiment.md)列出了可复现的例子。

## 使用自己的文档

`data/` 保留原始三篇示例。可替换为自己有权限使用的 TXT、Markdown 或带文本层的 PDF。支持子目录，扫描件需要先做 OCR。演示索引在 `demo/chroma_db/`，通用索引在仓库根目录的 `chroma_db/`。

```powershell
python src/ingest.py
python -m streamlit run src/app.py
python src/query.py -v "RRF 的公式是什么？"
python src/query.py --crag --check "BM25 的局限是什么？"
python src/query.py --no-rerank "什么是查询改写？"
```

- 入库以相对路径区分同名文件，Markdown 分块保留标题。正文以字符计长，无法保证不超过模型的 token 上限。
- 新索引先分批写入独立集合，校验完成后原子替换 `chunks.json`。已有读者继续使用旧集合，重建后应重启应用或选择重新加载。首次加载会对照库内文本，耗时随规模增加。
- 为避免影响读者，旧集合和失败构建的临时集合不自动删除。清理前先停止读写并备份目录，通过 Chroma 核对集合名，保留 `chunks.json` 的 `collection` 所指集合。旧数组格式对应 `knowledge_base`。
- `--crag` 最多改写检索一次，按原问题复审结果。`--check` 在展示前检查引用编号并请求模型核验，最多重写并复核一次。这些选项会增加延迟和 API 开销。关闭重排后不适用 0.3 阈值。
- 通用问答会将问题、命中片段或近期历史发送给模型服务。界面仅供本机演示，没有用户隔离。引用编号和模型复核均无法独立保证事实正确。

## 回归测试

```powershell
python -m unittest discover -s tests -v
node tests/browser_search.cjs
```

Python 测试只需 `python-dotenv`，不需要模型或密钥。JavaScript 测试使用 Node.js 内置模块。通用示例另有 `python src/eval.py` 和可选的 `--llm` 模型评审模式。更换 `data/` 后要同步维护 `src/eval_set.json` 里的题目和来源。

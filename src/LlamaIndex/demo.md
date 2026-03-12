# PRD - RAG Demo (`demo.py`)

## 1. 目标

该脚本用于搭建一个可快速验证的 RAG（Retrieval-Augmented Generation）最小闭环：

- 读取本地文档
- 文本切块并向量化
- 构建/加载向量索引
- 基于相似检索进行问答

重点目标是减少重复索引带来的耗时，支持本地实验的快速迭代。

## 2. 当前技术方案

- 编排框架：`LlamaIndex`
- 文档读取：`SimpleDirectoryReader`
- 切块策略：`SentenceSplitter(chunk_size=300, chunk_overlap=50)`
- 向量模型：`OpenAIEmbedding`（可通过 OpenAI 兼容接口调用阿里百炼）
- 大语言模型：`OpenAI` 客户端（同样走兼容接口）
- 索引类型：`VectorStoreIndex`
- 索引持久化：`storage_context.persist(...)` + `load_index_from_storage(...)`
- 配置管理：`.env` + 环境变量

## 3. 核心流程

1. 启动时加载环境变量并配置 `LLM/Embedding`。
2. 检查 `storage` 目录是否已有索引。
3. 若已有索引：直接加载并查询。
4. 若无索引：读取文档 -> 切块 -> 向量化 -> 建索引 -> 持久化，再查询。

## 4. 注意事项

- API 鉴权：必须配置 `OPENAI_API_KEY`。
- 兼容网关：必须配置 `OPENAI_BASE_URL`（阿里百炼请使用对应地域的 compatible-mode URL）。
- 模型一致性：更换 `EMBED_MODEL` 后应删除旧 `storage` 并重建索引，避免向量维度或分布不一致问题。
- 文档目录：默认读取 `data` 目录；目录为空会直接抛错。
- 成本与时延：首次建索引会调用 embedding，耗时和费用相对高；复用持久化索引可显著降低重复开销。
- 配置生效时机：当前 `demo.py` 中部分配置在模块加载时读取，建议实际运行前确保环境变量已就绪。

## 5. 方案优点

- 迭代效率高：索引持久化后，重复实验无需重新向量化。
- 兼容性好：基于 OpenAI 兼容接口，可切换 OpenAI 与阿里百炼等平台。
- 结构清晰：索引构建与索引加载逻辑分离，便于后续扩展。
- 可维护性强：配置项集中在环境变量，便于多环境迁移。

## 6. 后续可扩展方向

- 增加命令行参数（query、top_k、docs_dir、persist_dir）。
- 增加重建索引开关（如 `--rebuild`）。
- 支持多数据源与增量更新。
- 加入检索评估（召回率、命中率、答案引用质量）。

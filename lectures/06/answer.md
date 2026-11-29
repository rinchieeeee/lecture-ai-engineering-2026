# 第6回 解答

## 演習

<!-- [tool call] の行は、表示された行をそのまま貼り付けてください。終わらなかった STEP は、空欄のままでかまいません。 -->

- STEP 1 のツールの名前：glossary_search_glossary
- STEP 2 の [tool call]：glossary_search_glossary({'query': '3レベル'})
- STEP 3 の [tool call]：fetch_fetch({'url': 'https://modelcontextprotocol.io/'})
- STEP 4 の [tool call]：aws_aws___search_documentation({'search_phrase': 'Amazon S3 versioning overview', 'topics': ['general']})
- 気づき・疑問：

## 宿題

<!-- 基礎・実装・発展のどれか1つに取り組めば完了です。 -->

### 基礎

- 取り組んだレベル：基礎
- やったこと：
  - `app/mcp_server.py` に `server.tool()(tools.get_lecture_summary)` を追加し、`get_lecture_summary` を MCP サーバーのツールとして公開した（`app/mcp_servers.json` と `app/mcp_agent.py` は変更していない）。
  - `uv run python -m app.mcp_agent --list-tools` でツール一覧を確認し、`uv run python -m app.mcp_agent --trace "第2回では何を学びますか？"` でツール呼び出しを確認した。
  - `uv run pytest -q` を実行し、全テストが通ることを確認した。
- 結果：
  - `--list-tools` の出力で、エージェント側を変更せずにモデルに見えているツールが 8 個になり、`[glossary_get_lecture_summary]`（引数: `{"lecture": {"title": "Lecture", "type": "integer"}}`）が追加されたことを確認した。
  - `--trace "第2回では何を学びますか？"` の実行で `[tool call] glossary_get_lecture_summary({'lecture': 2})` が呼ばれ、第2回（ファインチューニングとLoRA）の要点を基にした回答が返った（`[usage] 入力 5,942 tokens / 出力 208 tokens / モデル応答 2 回`）。
  - `uv run pytest -q` は 77 passed となった。
- 気づき・疑問：
  - MCP クライアントは起動時にサーバーへツール一覧を問い合わせる仕組みのため、サーバー側（`app/mcp_server.py`）に 1 行追加するだけで、エージェント側のコードや設定を変えずに新しいツールが利用可能になることが確認できた。

### 実装

- 取り組んだレベル：実装
- やったこと：
  - 第3回で実装した `make_quiz` を `app/mcp_server.py` に `server.tool()(tools.make_quiz)` として追加・公開した。
  - `app/tools.py` の `make_quiz` について、存在しない回（範囲外）の引数が渡されたときに用意されている回も併記した分かりやすいメッセージを `return` するよう改善し、存在確認も含めてツールを使うよう docstring を更新した。また、`tests/test_tools.py` と `tests/test_mcp_server.py` のテストを更新・追加した。
  - `uv run python -m app.mcp_agent --list-tools` および `uv run --env-file .env python -m app.mcp_agent --trace "第99回のクイズを作って"` を実行し、範囲外メッセージの伝わり方を確認した。
  - `uv run pytest -q` を実行し、全テストが通ることを確認した。
- 結果：
  - `--list-tools` の出力でモデルに見えているツールが 9 個になり、`[glossary_make_quiz]`（引数: `{"lecture": {"title": "Lecture", "type": "integer"}}`）が追加されたことを確認した。
  - `--trace "第99回のクイズを作って"` の実行で `[tool call] glossary_make_quiz({'lecture': 99})` が呼ばれ、`[tool return] glossary_make_quiz -> 第99回の用語はまだありません。用意されている回: 1, 2, 3, 4, 6…` がモデルへ渡り、用意されている回（第1・2・3・4・6回）を案内する回答が返った（`[usage] 入力 5,709 tokens / 出力 78 tokens / モデル応答 2 回`）。
  - `uv run pytest -q` は 78 passed となった。
- 気づき・疑問：
  - 範囲外の引数を例外ではなく分かりやすい文字列として `return` すると、`[tool error]` ではなく通常の `[tool return]` としてそのままモデルに渡り、モデルが案内メッセージに活かせることを確認できた。
  - docstring に「存在確認も含めて必ず使う」と明記する前は、第99回に対してモデルが自前で「存在しない」と判断してツールを呼ばずに応答してしまったため、ツール説明文の書き方がツール呼び出しの有無に直結することも実感した。

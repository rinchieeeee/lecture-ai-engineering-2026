# 第7回 解答

## 演習

<!-- アカウント ID・メールアドレス・トークン・パスワード・画面の URL は書かないでください。`aws sts get-caller-identity` の `Arn` にはメールアドレスが含まれるので貼りません。plan は、problem.md の STEP 3 の手順 5 のコマンド（`terraform show -no-color day7.tfplan | sed ...`）の結果から貼ります。終わらなかった STEP は、空欄のままでかまいません。 -->

- STEP 3 の plan の最後の行：Plan: 36 to add, 0 to change, 0 to destroy.
- STEP 3 の plan のうち、`aws_lambda_function.chat` のブロック（`# aws_lambda_function.chat will be created` の行から、対応する `}` まで）：

```text
# aws_lambda_function.chat will be created
  + resource "aws_lambda_function" "chat" {
      + architectures                  = (known after apply)
      + arn                            = (known after apply)
      + code_sha256                    = (known after apply)
      + filename                       = "./.build/chat_lambda.zip"
      + function_name                  = "simplechat-chat"
      + handler                        = "index.lambda_handler"
      + id                             = (known after apply)
      + invoke_arn                     = (known after apply)
      + last_modified                  = (known after apply)
      + memory_size                    = 128
      + package_type                   = "Zip"
      + publish                        = false
      + qualified_arn                  = (known after apply)
      + qualified_invoke_arn           = (known after apply)
      + region                         = "us-east-1"
      + reserved_concurrent_executions = -1
      + response_streaming_invoke_arn  = (known after apply)
      + role                           = (known after apply)
      + runtime                        = "python3.14"
      + signing_job_arn                = (known after apply)
      + signing_profile_version_arn    = (known after apply)
      + skip_destroy                   = false
      + source_code_hash               = "97za2F2JQ5p2DkQFhVZZKgsRebHPG5rElraaqnXIPoM="
      + source_code_size               = (known after apply)
      + tags_all                       = {
          + "Environment" = "Dev"
          + "ManagedBy"   = "Terraform"
          + "Project"     = "simplechat"
        }
      + timeout                        = 30
      + version                        = (known after apply)

      + environment {
          + variables = {
              + "MODEL_ID"                = "us.amazon.nova-lite-v1:0"
              + "SHARED_BEDROCK_ROLE_ARN" = "arn:aws:iam::<ACCOUNT_ID>:role/simplechat-shared-bedrock"
            }
        }

      + ephemeral_storage (known after apply)

      + logging_config (known after apply)

      + tracing_config (known after apply)
    }
```

- STEP 4 の apply の最後の行：Apply complete! Resources: 36 added, 0 changed, 0 destroyed.
- STEP 4 の `cloudfront_distribution_id`：E97CNC34Q5OMB
- STEP 5 のログイン前の API の結果（`curl` の 1 行目）：HTTP/2 401
- STEP 5 の Lambda のログ（STEP 5 の手順 7 のコマンドで表示された行）：

```text
2026-12-06T15:30:05.299000+00:00 2026/12/06/[$LATEST]99b9f40a3f1c41fea1ac3e84f8c15a61 Using model: us.amazon.nova-lite-v1:0
2026-12-06T15:30:08.509000+00:00 2026/12/06/[$LATEST]99b9f40a3f1c41fea1ac3e84f8c15a61 Bedrock response: {"output": {"message": {"content": [{"text": "強化学習（Reinforcement Learning, RL）は、機械学習の一分野で、エージェントが環境と相互作用し、経験から学習を行う方法を研究する分野です。主な特徴は、エージェントが試行錯誤を通じて最適な行動戦略を見つけ出すプロセスを模倣していることです。以下に強化学習の基本概念を説明します。\n\n### 主要な概念\n\n1. **エージェント (Agent)**：\n   - 環境の中で行動し、報酬を得ようとする主体です。\n\n2. **環境 (Environment)**：\n   - エージェントが存在する世界。エージェントの行動によって状態が変化します。\n\n3. **状態 (State, \\( s \\))**：\n   - 環境の具体的な状況を表します。状態空間 (State Space) はすべての可能な状態の集合です。\n\n4. **行動 (Action, \\( a \\))**：\n   - エージェントが選択できる動作の集合です。行動空間 (Action Space) はすべての可能な行動の集合です。\n\n5. **報酬 (Reward, \\( r \\))**：\n   - エージェントが行動の結果として得る即時的な報酬です。長期的な目標（価値）を達成するためにこの報酬を最大化することが目標となります。\n\n6. **ポリシー (Policy, \\( \\pi \\))**：\n   - 状態に基づいて行動を選択する戦略です。ポリシーは確率的または決定論的です。\n\n7. **価値関数 (Value Function)**：\n   - 状態または状態-行動対に対する価値を評価する関数です。主な種類には状態価値関数 \\( V(s) \\) と状態-行動価値関数 \\( Q(s, a) \\) があります。\n\n### アルゴリズム\n\n1. **価値関数法 (Value Function Methods)**：\n   - **Q学習 (Q-Learning)**：\n     最も基本的な強化学習アルゴリズムの一つ。状態-行動対に対する価値関数 \\( Q(s, a) \\) を更新します。\n   - **状態価値法 (State-Value Methods)**：\n     状態に対する価"}], "role": "assistant"}}, "stopReason": "max_tokens", "usage": {"inputTokens": 8, "outputTokens": 512, "totalTokens": 520, "cacheReadInputTokenCount": 0, "cacheWriteInputTokenCount": 0}}
2026-12-06T15:30:08.519000+00:00 2026/12/06/[$LATEST]99b9f40a3f1c41fea1ac3e84f8c15a61 REPORT RequestId: 6e5d114d-f16b-42ea-95d9-7ff106411888    Duration: 5064.78 ms    Billed Duration: 5446 ms        Memory Size: 128 MB    Max Memory Used: 90 MB  Init Duration: 380.58 ms
```

- 気づき・疑問：

## 宿題

<!-- 基礎・実装・発展1・発展2の順に進め、できたところまで書いて提出します。 -->

- どこまで進んだか：基礎 / 実装 / 発展1 / 発展2
- やったこと：
- 基礎の記録（動作・公開範囲・構成・月額試算。実装・発展1・発展2 は下の欄に書きます）：
- AI ツールを使った箇所と、自分で確かめた範囲：
- 気づき・疑問：

### 基礎
動作:
- 時刻: 2026-12-06T15:30:08.509000+00:0
- モデル: us.amazon.nova-lite-v1:0
- token 数
     - input token: 8
     - output token: 512
- 実行時間: 5064.78(ms)

公開範囲:
- 誰が使えるか？
     - terafform.tfvars ファイルの `allowed_emails` でログインできるメールアドレスを制限
     - また、`allowed_account_ids` で指定された aws アカウントID
- ログインしないと何ができないか？
     - chat へのリクエスト(リクエストが拒否される)

構成:
演習で作るアプリの表にある、CloudFront, S3, API Gateway , Lambda, Bedrock, Cognito は下記のリソースにあたる
- CloudFront: aws_cloudfront_distribution.website
- S3:
     - aws_s3_bucket.website
     - aws_s3_object.*
- API Gateway: aws_api_gateway
- Lambda: aws_lambda_function.chat
- Cotnito: aws_cognito_user_pool.chatbot

月額試算:
約$12.34
算出するに当たり、下記の仮定をおいた。
- 1ヶ月の想定質問数: 100,000回
- Amazon Nova Lite (Bedrock) の100万トークンあたりの値段
     - input token: $0.06
     - ouput token: $0.24
- 1回あたりの input/output token 数の目安
     - input: 8
     - output: 512

### 実装 の記録

<!-- 実装まで進んだら書きます。 -->

- 変更したところと理由：
- plan の差分（最後の行と、変わるリソース）：
- 変更の前後の結果（同じ質問での違い）：
- 戻し方と、戻した結果：

### 発展1 の記録

<!-- 発展1 まで進んだら書きます。API キーは書きません。 -->

- 接続先と、使ったモデル：
- API の仕様（認証・リクエストとレスポンスの形）：
- API キーの渡し方：
- 観測した失敗と、その原因・修正の根拠：
- 動作の結果（Lambda のログなど）：
- 元に戻した結果（発展2 に進む場合。plan の最後の行と、ログの `Using model:`）：

### 発展2 の記録

<!-- 発展2 まで進んだら書きます。plan やログは、必要な部分を貼り付けてかまいません（アカウント ID・メールアドレスは伏せます。plan は STEP 3 の手順 5 のコマンドの結果から貼ります）。 -->

- 2-1 判断の基準（Green を出す前に決めたもの）：
- 2-1 Green の変更：
- 2-1 各段階の plan の最後の行（エイリアス化・カナリア・切り替え・切り戻し）：
- 2-1 カナリアの結果（バージョンごとの回数、ログで見た違い）：
- 2-1 切り替えたか、切り戻したか、その理由：
- 2-1 切り戻しにかかった時間：
- 2-1 Terraform を通さずに切り戻したときの plan と、どちらにそろえたか：
- 2-2 使った AI と、指示（貼り付け）：
- 2-2 ① デプロイの報告と、自分の判断：
- 2-2 ② カナリアの状況の報告と、自分の判断：
- 2-2 ③ 切り替えの報告と、自分の判断：
- 2-2 AI の誤り・ルールに反した動き、自分で行った 2-1 との違い：

## 片付け

<!-- 宿題まで書き終え、もう AWS を使わないと決めたときに片付けて、この欄を書いて push します。
     期限を過ぎても発展を続ける場合は「後で行う」を選んで予定の時期を書き、片付けたらこの欄を書き直して push します。 -->

- 片付けの状況：済 / 後で行う（予定の時期：　　）
- `terraform destroy` の最後の行：
- state 用のバケットの削除（`delete-state-bucket.sh` の最後の行。バケット名に含まれるアカウント ID は伏せます）：

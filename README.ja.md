# DotAnim — FBX不要！Blender ⇔ Unity `.anim` 直接インポート＆エクスポート

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

![DotAnim Cover](assets/dotanim_cover_16x9.jpg)

**Blender 4.2 LTS–5.3+** と **Unity 2022.3 / Unity 6** の間で Unity の `.anim`（AnimationClip）を直接双方向に読み書きできる、外部依存ゼロの純 Python 拡張機能です。FBX の再インポート地獄から解放されます。

---

## インストールとクイックスタート

1. 以下の公式配布ページから `dotanim-1.4.0.zip` をダウンロードします（**解凍不要**）：
   - **BOOTH**：[hysz001.booth.pm/items/9267860](https://hysz001.booth.pm/items/9267860)
   - **Gumroad**：[shijester.gumroad.com/l/dotanim](https://shijester.gumroad.com/l/dotanim)
   - **GitHub Releases**：[最新リリース](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest)
2. Blender 4.2 以降で **編集 → プリファレンス → エクステンションを入手** → 右上メニュー → **ディスクからインストール** を選び、`dotanim-1.4.0.zip` を選択します。
3. アーマチュアを選択し、3D ビューのサイドバー（`N` キー）にある **DotAnim** タブを開きます。
4. アドオン設定から、Blender の言語設定に追従させるか、**日本語**・**English**・**简体中文**・**繁體中文** を即座に切り替えられます。

---

## DotAnim でできること

DotAnim は、単体で完結する無料オープンソースの Blender ⇔ Unity `.anim` 双方向同期拡張です：

- **双方向 `.anim` 入出力**：**Legacy**・**Generic**・**Humanoid** のテキスト `.anim` を FBX 経由なしで直接インポート＆エクスポート。
- **Unity YAML `v7` / `v8` / `v6` 対応**：Unity 2022.3（`serializedVersion: 7`）をデフォルトとし、Unity 6（`v8`）や旧形式（`v6`）も実機検証済みスキーマで出力可能。
- **BlendShape（シェイプキー）対応**：表情アニメーションも自動同期（Blender 4.4+ はネイティブ `KEY` スロット、4.2–4.3 はコンパニオンアクションで互換動作）。
- **Humanoid マッピング＆キャリブレーション**：ワンクリック **自動マッピング**（Unity FBX・Auto-Rig Pro デフォームボーン優先・Mixamo・VRM・MMD・UE5 対応）、55 ボーン手動編集、`.ht` / `.fbx.meta` 入出力、プリセット保存。
- **単一アクションのビジュアル依存グラフ出力（Visual Depsgraph）**：**自動**・**F カーブ**・**ビジュアル依存グラフ** を選択可能。Auto-Rig Pro や Rigify、コンストレイント／IK／ドライバーを含むリグでもそのまま正しく出力できます。
- **外部依存ゼロ・4 言語ネイティブ UI**：Python 3.11–3.13 標準ライブラリのみで動作し、Blender 4.2 LTS–5.3+ に対応。

---

## DotAnim Pro の拡張機能

高度なカーブ編集、モーション修正、VRChat 向け自動化やバッチ処理が必要なクリエイター・スタジオ向けに、**DotAnim Pro** は DotAnim の全機能に加えて以下を提供します：

- **編集しやすいカーブ＆モーション調整**：編集可能なスパースベジェ変換、ジンバルロック対策済み連続 `YXZ`/`XYZ` オイラー展開、密なモーションキャプチャのカーブフィッティング（`_RawExact` 自動バックアップ付き）、非破壊 NLA `COMBINE` 微調整レイヤー（`Unity_Base` + `_Tweak`）。
- **フレーム範囲のゼロ起点トリミング**：2D De Casteljau によるシーン範囲／プレビュー範囲のロスレス切り出し。
- **Auto-Rig Pro 並行ツイスト補正**：前腕のねじれ再配分により、大きな回転でも手首のボリューム崩れを防止。
- **95 マッスルワークベンチ＆足滑り防止**：7 マクロ＋95 マッスルリアルタイムワークベンチ、解析的 Soft-IK フットロック／ピン留め、重心 Root Motion プレビュー、Loop Match / Loop Pose ループ閉じ処理。
- **2D/3D リアルタイム診断＆独立ソースリグ**：Vulkan 2D/3D ビューポート診断オーバーレイ、制御リグ向け 55 ボーン独立 Source Rig 自動生成。
- **VRChat ＆ バッチパイプライン**：ワンクリック **VRChat AV3** Action（身体）＋ FX（表情）自動分離出力、`M × N` 一括リターゲット、マルチプロセス CLI、外部モーションコンパイラ（**SMPL-X** / **BVH** / **MMD VMD** / **ARKit・Audio2Face**）、**ComfyUI** ノード。

*DotAnim Pro は **BOOTH** および **Gumroad** にて買い切り型で提供しています（購入バージョンの永続利用、`v1.x` サイクル全体の無料アップデート、および GPL-3.0-or-later の Python ソースコード一式を含みます）。*

---

## DotAnim Pro へのスムーズな移行

- **競合ゼロの共存設計**：DotAnim（`dotanim`）と DotAnim Pro（`dotanim_pro`）は拡張機能 ID と名前空間が完全に分離されています。両方有効でも DotAnim 側がサイドバーとメニューを静かに譲るため、衝突や重複表示は起きません。
- **`.blend` データのそのまま引き継ぎ**：ボーンマッピングとキャリブレーションは共通カスタムプロパティ（`dotanim_rig_profile_v1`）に保存され、Pro 移行後も再設定不要です。
- **ユーザープリセットの自動移行**：DotAnim Pro 初回起動時にローカルの DotAnim プリセットを読み取り専用で自動コピーします（元ファイルは変更・削除しません）。

---

## よくあるトラブルシューティング

- **Unity の Animation ウィンドウで黄色い `(Missing!)` が出る**：`Animator` ルート配下の階層パスまたは大文字・小文字が対象と一致していません（例：`Body` と `Avatar/Body`）。エクスポート設定の階層プレフィックスとメッシュパスを確認してください。
- **VRChat の FX / Gesture で表情が戻らない・上書きされる**：コントローラー内の Write Defaults（WD On / WD Off）方針を統一し、テストアバター上で最終的な Avatar Mask を確認してください。
- **macOS（Apple Silicon）**：純 Python コアと `.anim` 入出力はクロスプラットフォーム動作します。macOS 特有の UI や表示差異があれば、診断情報を添えて Issue でご報告ください。

---

## 開発者・サポート

**Hysz Studio**（Blender・Unity・VRChat 向けのアニメーションおよび 3D アセットパイプラインに特化した個人ツール開発スタジオ）が開発・保守しています。

- **不具合報告・動作検証**：[GitHub Issues](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/issues) までお寄せください。アドオン設定の「診断情報をコピー」の結果を貼り付けていただくと迅速に確認できます。
- **購入・ダウンロードのお問い合わせ**：BOOTH / Gumroad のメッセージ、または `shij8878@gmail.com`（EN / JA）・`9395885979@qq.com`（ZH）。
- **返信目安**：個人保守のため、通常 **72 時間以内** または **週末にまとめて** 返信いたします。

---

## ライセンスと商標について

- 拡張エントリーポイントおよび Blender アダプター：`GPL-3.0-or-later`（[LICENSE](LICENSE)）
- 純 Python `dotanim/core/` モジュール：`MIT OR GPL-3.0-or-later`（[LICENSE-MIT](LICENSE-MIT)）
- ブランド・商標および非提携表記：[NOTICE.md](NOTICE.md)

*DotAnim は Hysz Studio による独立したプロジェクトであり、Unity Technologies または Blender Foundation との提携・協賛・公式認定関係はありません。Unity は米国およびその他の国における Unity Technologies またはその関連会社の商標または登録商標です。Blender は Blender Foundation の商標です。*

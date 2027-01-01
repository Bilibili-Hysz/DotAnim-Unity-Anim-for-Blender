# DotAnim — FBX不要！Blender ⇔ Unity `.anim` 直接インポート＆エクスポート

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

[![Blender Extensions](https://img.shields.io/badge/Blender_Extensions-DotAnim-F5792A?logo=blender&logoColor=white)](https://extensions.blender.org/add-ons/dotanim/)
[![GitHub Release](https://img.shields.io/github/v/release/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender?label=GitHub%20Releases)](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest)
[![Blender 4.2–5.3+](https://img.shields.io/badge/Blender-4.2%20LTS%E2%80%935.3%2B-265787)](https://extensions.blender.org/add-ons/dotanim/)

![DotAnim Cover](assets/dotanim_cover_16x9.jpg)

**Blender 4.2 LTS–5.3+** と **Unity 2022.3 / Unity 6** の間で Unity の `.anim`（AnimationClip）を直接双方向に読み書きできる、外部依存ゼロの純 Python 拡張機能です。FBX の再インポート地獄から解放されます。

**VRChat / VRM / MMD** アバターのモーションや BlendShape 表情クリップ編集、**Unity Humanoid / Generic / Legacy** スケルトンアニメーション、**Prefab / Camera** 階層アニメの同期に最適です。

---

## 実機比較＆スクリーンショット

![DotAnim 1.8 実機デモ — Blender 5.3 と Unity 6000.6 で同一 .anim を同期再生＋BlendShape 表情同期](assets/dotanim_demo_preview.gif)

*DotAnim から直接書き出した同一の `.anim` を Blender 5.3 と Unity 6000.6 で同期再生（FBX 不要）、および BlendShape 表情クリップの直接編集。*

![Blender 5.3 と Unity 6000.6 の同一フレーム比較](assets/blender_unity_compare.jpg)

![DotAnim 1.8 主な画面 — 2D ヒューマノイド HUD・クリップ管理＆イベント・BlendShape・Prefab／カメラ同期](assets/dotanim_ui_showcase.jpg)

---

## インストールとクイックスタート

1. **Blender 公式エクステンションからインストール（推奨・自動更新対応）**：
   - Blender 4.2 以降で **編集 → プリファレンス → エクステンションを入手** を開き、**`DotAnim`** で検索してインストールします（[extensions.blender.org/add-ons/dotanim](https://extensions.blender.org/add-ons/dotanim/) からも直接導入できます）。
   - **代替手段 — オフライン ZIP**：[GitHub Releases](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest) から `dotanim-<version>.zip` をダウンロードし（**解凍不要**）、**エクステンションを入手 → 右上メニュー → ディスクからインストール** で選択します。
   - **代替手段 — 自前リモートリポジトリ**：**エクステンションを入手 → リポジトリ → + → リモートリポジトリを追加** に `https://bilibili-hysz.github.io/DotAnim-Unity-Anim-for-Blender/index.json` を登録します。
2. アーマチュア、カメラ、エンプティ（Prefab ルート）、メッシュ、ライトのいずれかを直接選択し、3D ビューのサイドバー（`N` キー）で **DotAnim** タブを開きます。
3. DotAnim は Blender 標準の翻訳システムに登録されており、Blender のインターフェース言語（**編集 → プリファレンス → インターフェース → 翻訳**）に自動追従します。**日本語**・**English**・**简体中文**・**繁體中文** の UI およびツールチップに対応しています。

---

## 主な機能

DotAnim は、単体で完結する無料オープンソースの Blender ⇔ Unity `.anim` 双方向同期拡張です：

- **正確なソース保持（1:1）双方向 `.anim` 入出力＆不透明パススルー**：**Legacy**・**Generic**・**Humanoid** のテキスト `.anim` を FBX 経由なしで直接インポート＆エクスポート。ソーススナップショットによる元の Humanoid キー保持に加え、対応メタデータ（`m_WrapMode`・`m_Bounds`・`m_HasMotionFloatCurves`・イベント・整数バインディング・未割当トラック、および未変更タイムライン上の `m_PPtrCurves` / `pptrCurveMapping` / `m_IntCurves` 不透明パススルー——Unity ネイティブのマテリアルスロットや `SpriteRenderer.m_Sprite` バインディングを含む）を維持し、連続インポート時も既存アクションを保護します。
- **Import Unity FBX・バインドスケール保持＆Unity 補助スクリプト**：FBX インポート時に符号付きバインドスケールと元の Unity パス（`dotanim_unity_name`）を記録。任意有効化の **Unity Activation Tracks**（`GameObject.m_IsActive`）や MIT ライセンスの **Unity Editor Helper**（`unity-helper/DotAnimUnityHelper.cs`）も同梱しています。
- **Unity YAML `v7` / `v8` / `v6` 対応**：Unity 2022.3（`serializedVersion: 7`）をデフォルトとし、Unity 6（`v8`）や旧形式（`v6`）も実機検証済みスキーマで出力可能。
- **プレハブの階層とカメラ**：ルートを選択すると、複数階層にわたるオブジェクトのトランスフォームと子メッシュのシェイプキーを同期できます。カメラの向きを Blender と Unity の間で自動変換し、Unity 側の光学設定や画角（FOV）のカーブを上書きする場合は書き出しを中止します。
- **BlendShape（シェイプキー）対応**：表情アニメーションを自動同期（Blender 4.4–5.3+ のネイティブ `KEY` スロット、4.2–4.3 コンパニオンアクションと旧データ互換読み込み、メッシュ側に独立設定されたシェイプキーアクションに対応）。
- **2D ボーンマップ HUD・自動マッピング＆キャリブレーション**：ワンクリック **自動マッピング** が Unity FBX・VRChat / BOOTH / VRoid・PMX / MMD（日本語 / `mmd_tools` / 中国語）・UE4 / UE5 / MetaHuman・Rigify・Character Creator・Daz Genesis・Mixamo・Auto-Rig Pro デフォームボーン優先および前腕並列ツイスト復元に対応。対話型の **2D ボーンマップ HUD**、55 ボーン手動編集、`.ht` / `.fbx.meta` 入出力、JSON プリセット保存も利用可能です。
- **1.8.0 の自動マッピング対応追加**：UE5 Manny / Quinn（ヘルパー、ツイスト、IK ボーンを自動で除外して 55 本を割り当て）、VRM 1.0（親指の中手骨を含む）、Cascadeur、0 から始まる MMD の親指ボーン（親指０/１/２）に対応しました。
- **クリップ切り替え・フレーム範囲出力・安全なクイック再エクスポート**：1 つのパネルでボディ／表情クリップ切り替えとイベント確認、ソーススナップショット確認・解除、手動カーブ編集後の更新が可能。アクション全体または **シーン／プレビュー範囲** のサンプリング出力（`0.0s` 開始オプション付き）と、外部変更や複製／リネーム済みアクションの上書き確認および Blender 拡張ユーザー領域（`extension_path_user`・Unity `Assets/` 外）への 1 世代バックアップを備えた安全なクイック再エクスポートに対応しています。
- **ビジュアル依存グラフ出力（Visual Depsgraph）**：**自動**・**F カーブ**・**ビジュアル依存グラフ** を選択可能。コンストレイント／IK／ドライバーを含むリグでもそのまま正しく出力できます。
- **完全オフライン・外部依存ゼロ・4 言語ネイティブ UI**：Python 3.11–3.13 標準ライブラリのみで動作し、Blender 4.2 LTS–5.3+ に対応。[GitHub Releases](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/releases/latest) には日本語・英語・中国語の図解 PDF 基本版マニュアルを同梱しています。

---

## よくあるトラブルシューティング

- **Unity の Animation ウィンドウで黄色い `(Missing!)` が出る**：`Animator` ルート配下の階層パスまたは大文字・小文字が対象と一致していません（例：`Body` と `Avatar/Body`）。エクスポート設定の階層プレフィックスとメッシュパスを確認してください。
- **不透明パススルーと未対応セクションの仕様**：構造が有効な `m_PPtrCurves`（マテリアル切替・Sprite 参照など）と `m_IntCurves` は未変更タイムライン上でそのまま不透明パススルー保持されます（範囲クロップや YAML v6 ダウングレード時は書き出し前に明示開示・確認を行います）。値を含む `m_CompressedRotationCurves` と `isSerializeReferenceCurve` は破壊的上書きを防ぐため引き続きブロックされます。Humanoid IK ゴールカーブは再エクスポート用にそのまま保持されますが、IK ゴールのみのクリップでは Blender 側のボーンポーズカーブは生成されません。
- **VRChat の FX / Gesture で表情が戻らない・上書きされる**：コントローラー内の Write Defaults（WD On / WD Off）方針を統一し、テストアバター上で最終的な Avatar Mask を確認してください。
- **macOS（Apple Silicon）**：純 Python コアと `.anim` 入出力はクロスプラットフォーム動作します。macOS 特有の UI 差異があれば、診断情報を添えて Issue でご報告ください。

---

## 開発者・サポート

**Hysz Studio**（[Blender Extensions](https://extensions.blender.org/add-ons/dotanim/) 開発者名：**`KEJIA-SHI`**）が開発・保守しています（Blender・Unity 向けのアニメーションおよび 3D アセットパイプラインに特化した個人ツール開発スタジオ）。

- **不具合報告・動作検証**：[GitHub Issues](https://github.com/Bilibili-Hysz/DotAnim-Unity-Anim-for-Blender/issues) までお寄せください。アドオン設定の「診断情報をコピー」の結果を貼り付けていただくと迅速に確認できます。
- **その他のお問い合わせ**：`shij8878@gmail.com`（EN / JA）・`9395885979@qq.com`（ZH）。
- **返信目安**：個人保守のため、通常 **72 時間以内** または **週末にまとめて** 返信いたします。
- **上位商用版（任意）**：疎ベジェ圧縮、AI／モキャップノイズ除去、ソフト IK 足ロック、Unity CoM ルートモーション、クロスリグ一括リターゲット、VRChat AV3 分割、ゼロ `bpy` ヘッドレス CLI が必要な場合は、単体商用版の **DotAnim Studio**（[BOOTH](https://hysz001.booth.pm/items/9457363) · [Gumroad](https://shijester.gumroad.com/l/dotanim-studio)）も用意しています。

---

## ライセンスと商標について

- 拡張エントリーポイント、Blender アダプター、同梱ドキュメント：`GPL-3.0-or-later`（[LICENSE](LICENSE)）
- 純 Python `dotanim/core/` モジュール：`MIT OR GPL-3.0-or-later`（[LICENSE-MIT](LICENSE-MIT)）
- ブランド・商標および非提携表記：[NOTICE.md](NOTICE.md)

*DotAnim は Hysz Studio による独立したプロジェクトであり、Unity Technologies または Blender Foundation との提携・協賛・公式認定関係はありません。Unity は米国およびその他の国における Unity Technologies またはその関連会社の商標または登録商標です。Blender は Blender Foundation の商標です。*

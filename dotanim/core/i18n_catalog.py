# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""English message IDs and the Blender-independent Unity AnimationClip catalog."""

from __future__ import annotations

from typing import Any

SUPPORTED_LOCALES = ('en_US', 'zh_HANS', 'zh_HANT', 'ja_JP', 'zh_CN', 'zh_TW')
_I18N_CONTEXTS = ('DotAnim', 'DotAnim Pro')
_ALIASES = {'zh_CN': 'zh_HANS', 'zh_TW': 'zh_HANT'}

# English | Simplified Chinese | Traditional Chinese | Japanese
_ROWS = """\
DotAnim Pro|DotAnim Pro|DotAnim Pro|DotAnim Pro
DotAnim Pro is active and manages the workspace.|DotAnim Pro 已启用，当前工作区由 Pro 管理。|DotAnim Pro 已啟用，目前的工作區由 Pro 管理。|DotAnim Pro が有効で、ワークスペースを管理しています。
DotAnim is also enabled. You can safely disable or uninstall it.|DotAnim 也已启用，可以放心停用或卸载它。|DotAnim 也已啟用，可以放心停用或解除安裝。|DotAnim も有効になっています。無効化やアンインストールを行っても問題ありません。
Copy Diagnostic Info|复制诊断信息|複製診斷資訊|診断情報をコピー
Copy sanitized support information to the clipboard|将不含隐私信息的诊断内容复制到剪贴板|將不含隱私資訊的診斷內容複製到剪貼簿|個人情報を除いた診断情報をクリップボードにコピーします
Diagnostic info copied to the clipboard.|诊断信息已复制到剪贴板。|診斷資訊已複製到剪貼簿。|診断情報をクリップボードにコピーしました。
Online Manual|在线手册|線上手冊|オンラインマニュアル
Report a Bug|报告问题|回報問題|不具合を報告
Import DotAnim Presets Folder|导入 DotAnim 预设文件夹|匯入 DotAnim 預設資料夾|DotAnim のプリセットフォルダーをインポート
Copy missing JSON presets from the selected DotAnim presets folder|从所选 DotAnim 文件夹复制尚未存在的 JSON 预设|從選取的 DotAnim 資料夾複製尚未存在的 JSON 預設|選択した DotAnim フォルダーから未登録の JSON プリセットをコピーします
Could not copy presets from the selected folder.|无法从所选文件夹复制预设。|無法從選取的資料夾複製預設。|選択したフォルダーからプリセットをコピーできませんでした。
Could not access the DotAnim user presets folder.|无法访问 DotAnim 用户预设文件夹。|無法存取 DotAnim 使用者預設資料夾。|DotAnim のユーザープリセットフォルダーにアクセスできませんでした。
Copied {count} DotAnim presets.|已复制 {count} 个 DotAnim 预设。|已複製 {count} 個 DotAnim 預設。|DotAnim のプリセットを {count} 件コピーしました。
DotAnim Diagnostics|DotAnim 诊断信息|DotAnim 診斷資訊|DotAnim 診断情報
OS|操作系统|作業系統|OS
Blender Version|Blender 版本|Blender 版本|Blender バージョン
GPU Backend|GPU 后端|GPU 後端|GPU バックエンド
Extension ID|扩展 ID|擴充套件 ID|拡張機能 ID
Edition|版别|版本類型|エディション
Extension Version|扩展版本|擴充套件版本|拡張機能のバージョン
DotAnim and Pro Active|DotAnim 和 Pro 同时启用|DotAnim 和 Pro 同時啟用|DotAnim と Pro が同時に有効
Armature Bone Count|骨架骨骼数|骨架骨骼數|アーマチュアのボーン数
Inferred Rig Type|推断的骨架类型|推斷的骨架類型|推定リグタイプ
Last Error|上次错误|上次錯誤|直近のエラー
Preset Migration|预设迁移|預設移轉|プリセットの移行
Animation|动画|動畫|アニメーション
File access error|文件访问错误|檔案存取錯誤|ファイルアクセスエラー
Invalid input|无效输入|輸入無效|無効な入力
Operation failed|操作失败|操作失敗|操作に失敗しました
{operation}: {category}|{operation}：{category}|{operation}：{category}|{operation}：{category}
Unknown|未知|未知|不明
No Armature|无骨架|無骨架|アーマチュアなし
Yes|是|是|はい
No|否|否|いいえ
Use F-Curves on clean rigs and evaluate visual motion for constraints and drivers|普通骨架使用 F 曲线，有约束或驱动器时采样求值后的动作|一般骨架使用 F 曲線，有約束或驅動器時取樣求值後的動作|通常のリグでは F カーブを使い、制約やドライバーがある場合は評価後の動きをサンプリングします
Sample the evaluated Action, including constraints, IK and drivers|采样应用约束、IK 和驱动器后求值的动作|取樣套用約束、IK 和驅動器後求值的動作|制約、IK、ドライバーを含む評価済みのアクションをサンプリングします
Exit NLA Tweak Mode before visual export.|请先退出 NLA 微调模式，再执行视觉导出。|請先退出 NLA 微調模式，再執行視覺匯出。|ビジュアルエクスポートの前に NLA 調整モードを終了してください。
Import & Export|导入和导出|匯入和匯出|インポートとエクスポート
Humanoid Mapping|人形骨骼映射|人形骨架對應|Humanoid ボーンマッピング
Import a Unity .anim as an Action on the active armature.|将 Unity .anim 作为动作导入活动骨架。|將 Unity .anim 作為動作匯入作用中骨架。|Unity の .anim をアクティブなアーマチュアのアクションとしてインポートします。
Load a Humanoid mapping from a Unity template or FBX metadata.|从 Unity 模板或 FBX 元数据加载人形骨骼映射。|從 Unity 範本或 FBX 中繼資料載入人形骨架對應。|Unity テンプレートまたは FBX メタデータから Humanoid マッピングを読み込みます。
Save FBX Metadata (.fbx.meta)|保存 FBX 元数据 (.fbx.meta)|儲存 FBX 中繼資料 (.fbx.meta)|FBX メタデータを保存 (.fbx.meta)
Write the active rig’s Humanoid mapping as Unity FBX metadata.|将活动骨架的人形骨骼映射写入 Unity FBX 元数据。|將作用中骨架的人形骨架對應寫入 Unity FBX 中繼資料。|アクティブなリグの Humanoid マッピングを Unity の FBX メタデータに書き出します。
Select an FBX ModelImporter metadata file|请选择 FBX ModelImporter 元数据文件|請選擇 FBX ModelImporter 中繼資料檔案|FBX ModelImporter のメタデータファイルを選択してください
This armature has bone constraints. F-Curve export reads direct bone keyframes only.|此骨架含有骨骼约束。F 曲线导出只读取直接设置在骨骼上的关键帧。|此骨架含有骨骼約束。F 曲線匯出只讀取直接設定於骨骼的關鍵影格。|このアーマチュアにはボーンコンストレイントがあります。F カーブのエクスポートでは、ボーンに直接設定されたキーフレームのみを読み取ります。
Action has multiple layers. F-Curve export reads the primary layer.|该动作有多个层。F 曲线导出读取主层。|此動作有多個圖層。F 曲線匯出會讀取主要圖層。|アクションに複数のレイヤーがあります。F カーブのエクスポートではメインレイヤーを読み取ります。
Unity YAML Version|Unity YAML 版本|Unity YAML 版本|Unity YAML バージョン
Unity 2022.3+ (v7)|Unity 2022.3+（v7）|Unity 2022.3+（v7）|Unity 2022.3+（v7）
Unity 6 (v8)|Unity 6（v8）|Unity 6（v8）|Unity 6（v8）
Legacy 2019-2021 (v6)|旧版 2019–2021（v6）|舊版 2019–2021（v6）|旧バージョン 2019–2021（v6）
Write Unity serializedVersion 7 assets without reserialization diff|写入 Unity serializedVersion 7 资产，避免重新序列化产生格式差异|寫入 Unity serializedVersion 7 資產，避免重新序列化產生格式差異|Unity serializedVersion 7 でアセットを書き出し、再シリアル化による形式の差分を防ぎます
Write Unity 6 serializedVersion 8 assets with metaData fields|写入带有 metaData 字段的 Unity 6 serializedVersion 8 资产|寫入含有 metaData 欄位的 Unity 6 serializedVersion 8 資產|metaData フィールドを含む Unity 6 serializedVersion 8 アセットを書き出します
Write legacy serializedVersion 6 assets for older Unity editors|为旧版 Unity 编辑器写入 serializedVersion 6 资产|為舊版 Unity 編輯器寫入 serializedVersion 6 資產|旧バージョンの Unity エディター向けに serializedVersion 6 アセットを書き出します
Action has multiple layers; F-Curve export reads the primary layer. Use Depsgraph mode to export combined layers.|动作包含多个层，F 曲线导出仅读取主层。请使用依赖图模式导出合成结果。|動作包含多個圖層，F 曲線匯出僅讀取主層。請使用相依圖模式匯出合成結果。|アクションに複数のレイヤーがあります。F カーブのエクスポートでは主レイヤーのみを読み取ります。合成結果には依存グラフモードを使用してください。
Multi-layer Action: use Depsgraph export|多层动作：请使用依赖图导出|多圖層動作：請使用相依圖匯出|複数レイヤーのアクション：依存グラフでエクスポート
Export Frame Range|导出帧范围|匯出影格範圍|エクスポートするフレーム範囲
Action Range|动作范围|動作範圍|アクション範囲
Scene Range|场景范围|場景範圍|シーン範囲
Preview Range|预览范围|預覽範圍|プレビュー範囲
Export the full Action range|导出完整的动作范围|匯出完整的動作範圍|アクションの全範囲をエクスポート
Crop to the scene frame range and start at zero seconds|裁剪至场景帧范围并从零秒开始|裁剪至場景影格範圍並從零秒開始|シーンのフレーム範囲に切り詰めて 0 秒から開始
Crop to the preview range and start at zero seconds|裁剪至预览范围并从零秒开始|裁剪至預覽範圍並從零秒開始|プレビュー範囲に切り詰めて 0 秒から開始
Preview Range is disabled. Exporting the Scene Range.|预览范围未启用，将导出场景范围。|預覽範圍未啟用，將匯出場景範圍。|プレビュー範囲が無効のため、シーン範囲をエクスポートします。
Import Curve Mode|导入曲线模式|匯入曲線模式|インポートするカーブのモード
Exact Baked|精确烘焙|精確烘焙|精密ベイク
Editable Bezier|可编辑贝塞尔|可編輯貝茲|編集可能なベジェ
Bake transformed curves for exact playback|烘焙转换后的曲线以精确播放|烘焙轉換後的曲線以精確播放|変換したカーブをベイクして正確に再生
Transfer sparse keys or fit editable Bezier curves|传递稀疏键或拟合可编辑贝塞尔曲线|傳遞稀疏鍵或擬合可編輯貝茲曲線|疎なキーを転送するか、編集可能なベジェカーブに近似
Import Rotation Mode|导入旋转模式|匯入旋轉模式|インポートする回転のモード
Quaternion|四元数|四元數|クォータニオン
Euler YXZ|欧拉 YXZ|尤拉 YXZ|オイラー YXZ
Euler XYZ|欧拉 XYZ|尤拉 XYZ|オイラー XYZ
Keep Existing|保留现有模式|保留現有模式|現在のモードを維持
Import rotations as quaternions|以四元数导入旋转|以四元數匯入旋轉|回転をクォータニオンとしてインポート
Import rotations as continuous YXZ Euler angles|以连续的 YXZ 欧拉角导入旋转|以連續的 YXZ 尤拉角匯入旋轉|回転を連続した YXZ オイラー角としてインポート
Import rotations as continuous XYZ Euler angles|以连续的 XYZ 欧拉角导入旋转|以連續的 XYZ 尤拉角匯入旋轉|回転を連続した XYZ オイラー角としてインポート
Use each bone or object’s current rotation mode|使用各骨骼或物体的当前旋转模式|使用各骨骼或物件的目前旋轉模式|各ボーンやオブジェクトの現在の回転モードを使用
Fit Tolerance (Degrees)|拟合容差（度）|擬合容差（度）|近似の許容誤差（度）
Fit Editable Bezier|拟合可编辑贝塞尔曲线|擬合可編輯貝茲曲線|編集可能なベジェカーブに近似
Fit editable Bezier curves to the active Action and save a raw backup.|拟合活动动作中的贝塞尔曲线并保存原始备份。|擬合作用中動作的貝茲曲線並儲存原始備份。|アクティブアクションを編集可能なベジェカーブに近似し、元のアクションをバックアップします。
Fit Curves|拟合曲线|擬合曲線|カーブを近似
Fitted {before} keys to {after} ({ratio:.1%} reduction)|将 {before} 个键拟合为 {after} 个键（减少 {ratio:.1%}）|將 {before} 個鍵擬合為 {after} 個鍵（減少 {ratio:.1%}）|{before} 個のキーを {after} 個に近似しました（{ratio:.1%} 削減）
The active Action has no transform keyframes to fit|活动动作没有可拟合的变换关键帧|作用中動作沒有可擬合的變換關鍵影格|アクティブアクションに近似可能なトランスフォームキーがありません
Create NLA Tweak Layer|创建 NLA 精修层|建立 NLA 微調圖層|NLA 微調整レイヤーを作成
Lock the base Action in NLA and create a neutral pose tweak Action.|在 NLA 中锁定基础动作并创建中性的姿势精修动作。|在 NLA 中鎖定基礎動作並建立中性的姿勢微調動作。|NLA でベースアクションをロックし、ニュートラルなポーズ微調整アクションを作成します。
Add Tweak|添加精修层|新增微調層|微調整を追加
The active Action has no keyed pose bones|活动动作没有已设置关键帧的姿势骨骼|作用中動作沒有已設定關鍵影格的姿勢骨骼|アクティブアクションにキーが設定されたポーズボーンがありません
Could not move the Unity base to the bottom of the NLA stack|无法将 Unity 基础动作移至 NLA 堆栈底部|無法將 Unity 基礎動作移至 NLA 堆疊底部|Unity のベースアクションを NLA スタックの一番下に移動できませんでした
Reset Tweak Key|重置精修键|重設微調鍵|微調整キーをリセット
Reset selected pose bones to neutral deltas at the current frame.|在当前帧将选中的姿势骨骼恢复为中性增量。|在目前影格將選取的姿勢骨骼恢復為中性差值。|現在のフレームで選択したポーズボーンの差分をニュートラルに戻します。
Reset Key|重置键|重設鍵|キーをリセット
Select pose bones to reset|请选择要重置的姿势骨骼|請選取要重設的姿勢骨骼|リセットするポーズボーンを選択してください
Each Bezier point needs one keyframe type|每个贝塞尔点都需要一个关键帧类型|每個貝茲點都需要一個關鍵影格類型|各ベジェ点にキーフレームタイプが必要です
Unity AnimationClip Sync|Unity 动画片段同步|Unity 動畫片段同步|Unity アニメーションクリップ同期
Unity AnimationClip (.anim)|Unity 动画片段 (.anim)|Unity 動畫片段 (.anim)|Unity アニメーションクリップ (.anim)
Unity AnimationClip or Avatar Mapping|Unity 动画片段或 Avatar 映射|Unity 動畫片段或 Avatar 對應|Unity アニメーションクリップまたは Avatar マッピング
Import Unity .anim|导入 Unity .anim|匯入 Unity .anim|Unity .anim をインポート
Export Unity .anim|导出 Unity .anim|匯出 Unity .anim|Unity .anim をエクスポート
Quick Re-Export|快速重新导出|快速重新匯出|クイック再エクスポート
Batch Import Unity Clips|批量导入 Unity 片段|批次匯入 Unity 片段|Unity クリップを一括インポート
Batch Export Unity Clips|批量导出 Unity 片段|批次匯出 Unity 片段|Unity クリップを一括エクスポート
Push Active Action to NLA|将活动动作推送到 NLA|將作用中動作推送至 NLA|アクティブアクションを NLA に送る
Auto-Map Bones|自动映射骨骼|自動對應骨骼|ボーンを自動マッピング
Load Unity Bone Mapping|加载 Unity 骨骼映射|載入 Unity 骨骼對應|Unity ボーンマッピングを読み込む
Import Dropped Unity Files|导入拖放的 Unity 文件|匯入拖放的 Unity 檔案|ドロップした Unity ファイルをインポート
Save Unity Template (.ht)|保存 Unity 模板 (.ht)|儲存 Unity 範本 (.ht)|Unity テンプレートを保存 (.ht)
Save Mapping Preset|保存映射预设|儲存對應預設|マッピングプリセットを保存
Load Mapping Preset|加载映射预设|載入對應預設|マッピングプリセットを読み込む
Clear Mapping|清除映射|清除對應|マッピングをクリア
Estimate T-Pose|估算 T 姿势|估算 T 姿勢|T ポーズを推定
Freeze Snapshot|冻结快照|凍結快照|スナップショットを固定
Clear Snapshot|清除快照|清除快照|スナップショットをクリア
Sync from Pose|从姿势同步|從姿勢同步|ポーズから同期
Reset Muscles|重置肌肉|重設肌肉|マッスルをリセット
Mirror L↔R|左右镜像|左右鏡像|左右をミラー
Key Pose|为姿势插入关键帧|插入姿勢關鍵影格|ポーズにキーを挿入
Additive NLA Layer|NLA 叠加层|NLA 疊加圖層|加算 NLA レイヤー
Run Preflight Check|运行预检|執行預檢|事前チェックを実行
Refresh Diagnostics|刷新诊断|重新整理診斷|診断を更新
Bind Suitable Slot|绑定合适的槽位|繫結合適的插槽|適切なスロットを割り当てる
Fix Single Eye Mapping|修复单眼映射|修復單眼對應|片目のマッピングを修正
Remove Proxy Prefix|移除代理前缀|移除代理前綴|プロキシ接頭辞を除去
Limit Skin Weights to 4|将蒙皮权重限制为 4|將蒙皮權重限制為 4|スキンウェイトを 4 本に制限
Pick Active Bone|选取活动骨骼|選取作用中骨骼|アクティブボーンを割り当てる
Select Mapped Bone|选择已映射骨骼|選取已對應骨骼|マッピング済みボーンを選択
Toggle 3D Humanoid Overlay|切换 3D 人形叠加层|切換 3D 人形覆疊|3D ヒューマノイドオーバーレイを切り替え
Update Bone Collections|更新骨骼集合|更新骨骼集合|ボーンコレクションを更新
Refresh Queue|刷新队列|重新整理佇列|キューを更新
Toggle All|切换全部|切換全部|すべて切り替え
Run Checked Actions|运行勾选的动作|執行勾選的動作|チェックしたアクションを実行
Retarget Active Action|重定向活动动作|重新定位作用中動作|アクティブアクションをリターゲット
Batch Retarget Selected|批量重定向所选项|批次重新定位所選項目|選択項目を一括リターゲット
Auto Foot Lock|自动锁脚|自動鎖腳|足を自動ロック
Pin Range (Alt+Shift+P)|固定范围 (Alt+Shift+P)|固定範圍 (Alt+Shift+P)|範囲を固定 (Alt+Shift+P)
Toggle Root Motion Preview|切换根运动预览|切換根運動預覽|ルートモーションプレビューを切り替え
Evaluate Loop Match|评估循环衔接|評估循環銜接|ループのつながりを評価
Apply Loop Pose|应用循环姿势|套用循環姿勢|ループポーズを適用
Pick Humanoid Joint|选取人形关节|選取人形關節|ヒューマノイドの関節を選択
Humanoid HUD|人形 HUD|人形 HUD|ヒューマノイド HUD
Toggle Humanoid HUD|切换人形 HUD|切換人形 HUD|ヒューマノイド HUD を切り替え
Rig Mapping|骨架映射|骨架對應|リグマッピング
Presets & Bone Collections|预设与骨骼集合|預設與骨骼集合|プリセットとボーンコレクション
Preflight & Repairs|预检与修复|預檢與修復|事前チェックと修復
T-Pose & Calibration|T 姿势与校准|T 姿勢與校正|T ポーズとキャリブレーション
Muscle Workbench|肌肉工作台|肌肉工作台|マッスル作業台
Limit Alerts|限值警告|限制警示|可動域の警告
Individual Muscles|单项肌肉|個別肌肉|個別マッスル
Locomotion & Cleanup|移动与整理|移動與清理|移動とクリーンアップ
Foot Lock & Soft-IK|锁脚与柔性 IK|鎖腳與柔性 IK|足のロックとソフト IK
Root Motion Preview|根运动预览|根運動預覽|ルートモーションプレビュー
Loop Match|循环衔接|循環銜接|ループのつながり
Retarget & Batch|重定向与批处理|重新定位與批次處理|リターゲットと一括処理
Batch Retarget Matrix|批量重定向矩阵|批次重新定位矩陣|一括リターゲットマトリクス
Export Settings|导出设置|匯出設定|エクスポート設定
HUD Style|HUD 样式|HUD 樣式|HUD スタイル
3D Humanoid Overlay|3D 人形叠加层|3D 人形覆疊|3D ヒューマノイドオーバーレイ
Unity Export Preset|Unity 导出预设|Unity 匯出預設|Unity エクスポートプリセット
Use Clip FPS|使用片段帧率|使用片段影格率|クリップの FPS を使う
Use the clip's sample rate to map seconds to frames instead of the scene FPS|使用片段采样率将秒转换为帧|使用片段取樣率將秒轉換為影格|シーン FPS の代わりにクリップのサンプルレートで秒をフレームに変換
Push to NLA|推送到 NLA|推送至 NLA|NLA に送る
Import Target|导入目标|匯入目標|インポート先
Auto|自动|自動|自動
Use the active rig and follow the conflict setting|使用活动骨架并遵循冲突设置|使用作用中骨架並遵循衝突設定|アクティブリグと競合時の設定を使う
Active Rig Action|活动骨架动作|作用中骨架動作|アクティブリグのアクション
Assign the clip as the active Action|将片段指定为活动动作|將片段指定為作用中動作|クリップをアクティブアクションに設定
New NLA Strip|新建 NLA 片段|新增 NLA 片段|新規 NLA ストリップ
Add an NLA strip and keep the active Action|添加 NLA 片段并保留活动动作|新增 NLA 片段並保留作用中動作|アクティブアクションを維持して NLA ストリップを追加
New Source Rig|新建源骨架|新增來源骨架|新規ソースリグ
Build a clean Humanoid armature for the clip|为片段构建干净的人形骨架|為片段建立乾淨的人形骨架|クリップ用に新しいヒューマノイドアーマチュアを作成
On Conflict|发生冲突时|發生衝突時|競合時
Warn and Import|警告后导入|警告後匯入|警告してインポート
Report the conflict and assign the Action|报告冲突并指定动作|回報衝突並指定動作|競合を報告してアクションを割り当てる
Add an NLA strip for the clip|为片段添加 NLA 片段|為片段新增 NLA 片段|クリップを NLA ストリップとして追加
Create Source Rig|创建源骨架|建立來源骨架|ソースリグを作成
Import onto a new Humanoid armature|导入到新的人形骨架|匯入至新的人形骨架|新しいヒューマノイドアーマチュアにインポート
Abort|中止|中止|中止
Cancel import when conflicts are detected|检测到冲突时取消导入|偵測到衝突時取消匯入|競合を検出したらインポートを中止
Bone Names|骨骼名称|骨骼名稱|ボーン名
Unity|Unity|Unity|Unity
Mixamo|Mixamo|Mixamo|Mixamo
Use Unity Humanoid bone names|使用 Unity 人形骨骼名称|使用 Unity 人形骨骼名稱|Unity ヒューマノイドのボーン名を使う
Use Mixamo bone names|使用 Mixamo 骨骼名称|使用 Mixamo 骨骼名稱|Mixamo のボーン名を使う
Proportions|身体比例|身體比例|体の比率
Standard 1.70 m|标准 1.70 米|標準 1.70 公尺|標準 1.70 m
Use standard 1.70 metre T-pose proportions|使用身高 1.70 米的标准 T 姿势比例|使用身高 1.70 公尺的標準 T 姿勢比例|身長 1.70 m の標準 T ポーズの比率を使う
Clone Proportions|复制身体比例|複製身體比例|体の比率をコピー
Measure rest bones from the active armature if available|若有活动骨架，则测量其静置骨骼|若有作用中骨架，則測量其靜置骨骼|アクティブなアーマチュアがあればレストボーンを測定
Apply Humanoid IK Goals|应用人形 IK 目标|套用人形 IK 目標|ヒューマノイド IK ターゲットを適用
IK Goal Weight|IK 目标权重|IK 目標權重|IK ターゲットのウェイト
Start Frame|起始帧|起始影格|開始フレーム
Set Scene Frame Range|设置场景帧范围|設定場景影格範圍|シーンのフレーム範囲を設定
Sample Rate|采样率|取樣率|サンプルレート
Decimate Tolerance|关键帧简化容差|關鍵影格簡化容差|キー削減の許容値
Include Extra Transforms|包含额外变换|包含額外變換|追加のトランスフォームを含める
Include BlendShapes|包含混合形状|包含混合形狀|ブレンドシェイプを含める
Include Armature Prefix|包含骨架前缀|包含骨架前綴|アーマチュアの接頭辞を含める
Include Humanoid IK Goals|包含人形 IK 目标|包含人形 IK 目標|ヒューマノイド IK ターゲットを含める
Evaluation|求值|求值|評価
Fold Limb Twist|合并肢体扭转|合併肢體扭轉|手足のねじれを統合
Target Profile|目标配置|目標設定檔|ターゲットプロファイル
VRChat AV3 Split (Action + FX)|VRChat AV3 拆分（Action + FX）|VRChat AV3 拆分（Action + FX）|VRChat AV3 分割（Action + FX）
FX Mesh Path|FX 网格路径|FX 網格路徑|FX メッシュのパス
Strip Fingers from Action|从动作移除手指曲线|從動作移除手指曲線|アクションから指のカーブを除去
Include Subdirectories|包含子目录|包含子目錄|サブディレクトリを含める
All Object Actions|所有物体动作|所有物件動作|すべてのオブジェクトアクション
FBX Asset|FBX 资产|FBX 資產|FBX アセット
Optional FBX asset path when a package contains multiple rigs|资源包含多个骨架时可指定 FBX 资产路径|資源套件含多個骨架時可指定 FBX 資產路徑|パッケージに複数のリグがある場合は FBX アセットのパスを指定可能
Fill Missing Bones|补齐缺失骨骼|補齊缺少的骨骼|不足するボーンを補完
Also infer bones left unmapped in Unity metadata|同时推断 Unity 元数据中未映射的骨骼|同時推斷 Unity 中繼資料中未對應的骨骼|Unity メタデータで未割り当てのボーンも推定
Correction Action|修正动作|修正動作|補正アクション
Use Mirrored Bone|使用镜像骨骼|使用鏡像骨骼|左右対称のボーンを使う
Auto Stance|自动识别支撑期|自動辨識支撐期|接地期間を自動検出
Pin Range|固定范围|固定範圍|範囲を固定
Rotation Only|仅旋转|僅旋轉|回転のみ
Mid Translate|平移中间关节|平移中間關節|中間関節を移動
Use F-Curves on clean rigs and evaluate visual motion for constraints, drivers or NLA|普通骨架使用 F 曲线，有约束、驱动器或 NLA 时求值可见运动|一般骨架使用 F 曲線，有約束、驅動器或 NLA 時求值可見運動|通常は F カーブを使用し、コンストレイント、ドライバー、NLA がある場合は見た目の動きを評価
F-Curve Fast Path|F 曲线快速求值|F 曲線快速求值|F カーブで高速評価
Evaluate Action F-Curves directly|直接求值动作的 F 曲线|直接求值動作的 F 曲線|アクションの F カーブを直接評価
Visual Depsgraph (Read-Only)|可见依赖关系图（只读）|可見相依關係圖（唯讀）|依存グラフの見た目を評価（読み取り専用）
Sample the evaluated pose, including constraints, IK, drivers and NLA|采样求值后的姿势，包含约束、IK、驱动器和 NLA|取樣求值後的姿勢，包含約束、IK、驅動器與 NLA|コンストレイント、IK、ドライバー、NLA を含む評価済みポーズをサンプリング
Rest Pose|静置姿势|靜置姿勢|レストポーズ
Use the rig rest pose as Unity T-pose|将骨架静置姿势用作 Unity T 姿势|將骨架靜置姿勢用作 Unity T 姿勢|リグのレストポーズを Unity の T ポーズとして使う
Virtual T-Pose|虚拟 T 姿势|虛擬 T 姿勢|仮想 T ポーズ
Estimate Unity T-pose from the rig rest pose|根据骨架静置姿势估算 Unity T 姿势|根據骨架靜置姿勢估算 Unity T 姿勢|リグのレストポーズから Unity の T ポーズを推定
Manual Snapshot|手动快照|手動快照|手動スナップショット
Use a captured armature-space T-pose|使用捕获的骨架空间 T 姿势|使用擷取的骨架空間 T 姿勢|記録したアーマチュア空間の T ポーズを使う
External Avatar|外部 Avatar|外部 Avatar|外部 Avatar
Use the imported Unity avatar mapping and calibration data|使用导入的 Unity Avatar 映射和校准数据|使用匯入的 Unity Avatar 對應及校正資料|インポートした Unity Avatar マッピングとキャリブレーションデータを使う
Automatic|自动|自動|自動
Predict the export from the Action and clip override|根据动作与片段类型覆盖预测导出结果|根據動作與片段類型覆寫預測匯出結果|アクションとクリップタイプの上書き設定から出力を予測
Unity Standard|Unity 标准|Unity 標準|Unity 標準
Export a single Unity clip using the clip type override|按覆盖的片段类型导出单个 Unity 片段|依覆寫的片段類型匯出單一 Unity 片段|クリップタイプの上書き設定で Unity クリップを 1 つ出力
VRChat AV3|VRChat AV3|VRChat AV3|VRChat AV3
Export Humanoid Action and BlendShape FX clips|导出人形动作及混合形状 FX 片段|匯出人形動作及混合形狀 FX 片段|ヒューマノイドの Action とブレンドシェイプの FX クリップを出力
Generic Raw|原始通用|原始通用|Generic 生データ
Export a single Generic transform clip|导出单个通用变换片段|匯出單一通用變換片段|Generic トランスフォームクリップを 1 つ出力
Custom Limits|自定义限制|自訂限制|カスタム可動域
Minimum °|最小角度 °|最小角度 °|最小角度 °
Maximum °|最大角度 °|最大角度 °|最大角度 °
Muscle|肌肉|肌肉|マッスル
Human Bone|人形骨骼|人形骨骼|ヒューマノイドボーン
Rig Bone|骨架骨骼|骨架骨骼|リグのボーン
Mapping State|映射状态|對應狀態|マッピング状態
Bone Colors|骨骼颜色|骨骼色彩|ボーンカラー
Solo Group|独显分组|獨顯群組|ソログループ
None|无|無|なし
Queue Operation|队列操作|佇列操作|キューの操作
Pipeline|流程|流程|パイプライン
Export Folder|导出文件夹|匯出資料夾|エクスポートフォルダー
Import Folder|导入文件夹|匯入資料夾|インポートフォルダー
Reset Transforms|重置变换|重設變換|トランスフォームをリセット
Reset rig pose bases before batch import|批量导入前重置骨架姿势基准|批次匯入前重設骨架姿勢基準|一括インポートの前にリグのポーズ変換をリセット
Bake Source Constraints|烘焙源骨架约束|烘焙來源骨架約束|ソースのコンストレイントをベイク
Calibration|校准|校正|キャリブレーション
Use Snapshot|使用快照|使用快照|スナップショットを使う
Preview|预览|預覽|プレビュー
Region|区域|區域|領域
Find Muscle|查找肌肉|尋找肌肉|マッスルを検索
Follow Selected Bones|跟随所选骨骼|跟隨所選骨骼|選択ボーンに追従
Auto Sync Pose|自动同步姿势|自動同步姿勢|ポーズを自動同期
Sync workbench muscles automatically after frame changes or viewport edits|切换帧或编辑视口姿势后自动同步工作台肌肉|切換影格或編輯視埠姿勢後自動同步工作台肌肉|フレーム移動やビューポートでの編集後にマッスルを自動で同期
Live Monitor (12 Hz)|实时监视（12 Hz）|即時監視（12 Hz）|ライブ監視（12 Hz）
Refresh over-limit muscle warnings at 12 Hz during animation playback|播放动画时每秒刷新超限警告 12 次|播放動畫時每秒更新超限警示 12 次|再生中に可動域超過の警告を 12 Hz で更新
Key Bones|关键帧骨骼范围|關鍵影格骨骼範圍|キーを打つボーン
Auto-Key Edits|编辑时自动插入关键帧|編輯時自動插入關鍵影格|編集に自動キーフレーム
Key workbench muscle edits when Blender Auto Keying is active|启用 Blender 自动关键帧时记录工作台肌肉编辑|Blender 自動關鍵影格開啟時記錄工作台肌肉編輯|Blender の自動キーフレームが有効なときにマッスルの編集を記録
Source Rig|源骨架|來源骨架|ソースリグ
Root Motion|根运动|根運動|ルートモーション
Transfer BlendShapes|传递混合形状|傳遞混合形狀|ブレンドシェイプを転送
Clamp Muscle Limits|限制在肌肉可动范围内|限制在肌肉可動範圍內|マッスルの可動域に制限
Assign Result|指定结果|指定結果|結果を割り当てる
Push Result to NLA|将结果推送到 NLA|將結果推送至 NLA|結果を NLA に送る
Batch Actions|批处理动作|批次動作|一括処理するアクション
Batch Targets|批处理目标|批次目標|一括処理の対象
Translate DoF|平移自由度|平移自由度|移動の自由度
Export keyed translations on supported Humanoid bones|导出受支持的人形骨骼平移关键帧|匯出受支援的人形骨骼平移關鍵影格|対応するヒューマノイドボーンの移動キーを出力
Zero uses the Action sample rate|设为 0 时使用动作采样率|設為 0 時使用動作取樣率|0 の場合はアクションのサンプルレートを使う
Fold intermediate twist-bone rotations into parent limb muscles during visual export|可见姿势导出时将中间扭转骨骼的旋转合并到上级肢体肌肉|匯出可見姿勢時將中間扭轉骨骼的旋轉合併至上級肢體肌肉|見た目を出力する際、中間のねじれボーンの回転を親の四肢マッスルに統合
Auto T-Pose|自动 T 姿势|自動 T 姿勢|自動 T ポーズ
Calibrate the rig's rest pose to Unity's neutral T-pose|将骨架静置姿势校准到 Unity 中立 T 姿势|將骨架靜置姿勢校正至 Unity 中立 T 姿勢|リグのレストポーズを Unity の基準 T ポーズに合わせる
Tab|选项卡|分頁|タブ
Dock Corner|停靠角落|停駐角落|ドッキング位置
Opacity|不透明度|不透明度|不透明度
Scale|缩放|縮放|スケール
Line Width|线宽|線寬|線幅
Labels|标签|標籤|ラベル
T-Pose Ghost & Deviation|T 姿势残影与偏差|T 姿勢殘影與偏差|T ポーズのゴーストと偏差
Body CoM & Ground Contact|身体质心与触地|身體質心與接地|身体の重心と接地
Export Wireframe & Twist|导出线框与扭转|匯出線框與扭轉|出力ワイヤーフレームとねじれ
Ghost Opacity|残影不透明度|殘影不透明度|ゴーストの不透明度
Floating Alert (m)|悬空警告（米）|懸空警示（公尺）|浮き警告（m）
Soft Zone|柔性区间|柔性區間|ソフトゾーン
Stretch Cap|拉伸上限|拉伸上限|伸長上限
Stretch Mode|拉伸模式|拉伸模式|伸長モード
Blend Frames|混合帧数|混合影格數|ブレンドフレーム数
Left|左|左|左
Right|右|右|右
Lock Rotation|锁定旋转|鎖定旋轉|回転をロック
Pin Hands Instead of Feet|固定双手而非双脚|固定雙手而非雙腳|足の代わりに手を固定
Pin Start|固定起始帧|固定起始影格|固定の開始
Pin End|固定结束帧|固定結束影格|固定の終了
Timeline Additive Track|Timeline 叠加轨道|Timeline 疊加軌道|Timeline 加算トラック
Preview In Place (XZ)|原地预览（XZ）|原地預覽（XZ）|その場でプレビュー（XZ）
Bake Rotation|烘焙旋转|烘焙旋轉|回転をベイク
Bake Y|烘焙 Y|烘焙 Y|Y をベイク
Bake XZ|烘焙 XZ|烘焙 XZ|XZ をベイク
Original Orientation|原始朝向|原始朝向|元の向き
Original Y|原始 Y|原始 Y|元の Y
Original XZ|原始 XZ|原始 XZ|元の XZ
Height From Feet|以脚底为高度基准|以腳底為高度基準|足を高さの基準にする
Yaw Offset (°)|偏航偏移（°）|偏航偏移（°）|ヨーオフセット（°）
Level Offset|高度偏移|高度偏移|高さのオフセット
Export Clip Type|导出片段类型|匯出片段類型|出力クリップタイプ
Reuse the imported clip type, or use Generic for a Blender-authored Action|沿用导入的片段类型，Blender 创建的动作则使用 Generic|沿用匯入的片段類型，Blender 建立的動作則使用 Generic|インポート元のクリップタイプを使い、Blender で作成したアクションは Generic として出力
Humanoid|人形|人形|ヒューマノイド
Generic|通用|通用|汎用
Legacy|旧版|舊版|レガシー
Export mapped bone rotations as Unity muscle curves|将已映射骨骼的旋转导出为 Unity 肌肉曲线|將已對應骨骼的旋轉匯出為 Unity 肌肉曲線|割り当て済みボーンの回転を Unity マッスルカーブとして出力
Export as Unity Generic transform curves|导出为 Unity Generic 变换曲线|匯出為 Unity Generic 變換曲線|Unity Generic のトランスフォームカーブとして出力
Export as Unity Legacy transform curves|导出为 Unity Legacy 变换曲线|匯出為 Unity Legacy 變換曲線|Unity Legacy のトランスフォームカーブとして出力
All|全部|全部|すべて
Mapped|已映射|已對應|割り当て済み
Missing|缺失|缺少|未割り当て
Invalid|无效|無效|無効
Theme|主题|佈景主題|テーマ
Custom|自定义|自訂|カスタム
Retarget|重定向|重新定位|リターゲット
Batch Import|批量导入|批次匯入|一括インポート
Batch Export|批量导出|批次匯出|一括エクスポート
Anim|动画|動畫|アニメーション
Bind|绑定|繫結|バインド
Tpose|T 姿势|T 姿勢|T ポーズ
Body|身体|身體|体
Hands|双手|雙手|手
Face|面部|臉部|顔
Off|关闭|關閉|オフ
Fingers|手指|手指|指
Selected|所选|已選取|選択中
Nonzero|非零|非零|ゼロ以外
Scaled|按比例缩放|依比例縮放|スケール調整
In Place|原地|原地|その場
Static|静止|靜止|固定
Source Rig All|源骨架的所有动作|來源骨架的所有動作|ソースリグの全アクション
Active|活动项|作用中|アクティブ
All Humanoid Actions|所有人形动作|所有人形動作|全ヒューマノイドアクション
Selected Armatures|所选骨架|已選取的骨架|選択したアーマチュア
Active Only|仅活动项|僅作用中項目|アクティブのみ
Bottom Left|左下|左下|左下
Bottom Right|右下|右下|右下
Top Left|左上|左上|左上
Top Right|右上|右上|右上
Required Core|必需核心骨骼|必需核心骨骼|必須の基本ボーン
Optional Torso & Face|可选躯干与面部|選用的軀幹與臉部|任意の胴体と顔
Left Arm & Fingers|左臂与手指|左臂與手指|左腕と指
Right Arm & Fingers|右臂与手指|右臂與手指|右腕と指
Left Leg|左腿|左腿|左脚
Right Leg|右腿|右腿|右脚
Unmapped Auxiliary|未映射的辅助骨骼|未對應的輔助骨骼|未割り当ての補助ボーン
Unity Humanoid|Unity 人形|Unity 人形|Unity ヒューマノイド
Body & Head|躯干与头部|軀幹與頭部|胴体と頭
Left Arm|左臂|左臂|左腕
Right Arm|右臂|右臂|右腕
Left Hand|左手|左手|左手
Right Hand|右手|右手|右手
Open Close|张开与闭合|張開與閉合|開閉
Left Right|左右摆动|左右擺動|左右
Roll Left Right|左右滚转|左右滾轉|左右の回転
In Out|内收与外展|內收與外展|内外
Roll In Out|内外旋转|內外旋轉|内外の回転
Finger Open Close|手指屈伸|手指屈伸|指の曲げ伸ばし
Finger In Out|手指并拢与张开|手指併攏與張開|指の開閉
Mapping|映射|對應|マッピング
Check the Action slot|检查动作槽位|檢查動作插槽|アクションスロットを確認
Required bindings need review|请检查必需的绑定|請檢查必需的繫結|必須の割り当てを確認
No Action|无动作|無動作|アクションなし
No OBJECT slot|无 OBJECT 槽位|無 OBJECT 插槽|OBJECT スロットなし
Select an armature|选择一个骨架|選取一個骨架|アーマチュアを選択
Import|导入|匯入|インポート
Export|导出|匯出|エクスポート
Auto-Map|自动映射|自動對應|自動マッピング
Load Avatar|加载 Avatar|載入 Avatar|Avatar を読み込む
Clear|清除|清除|クリア
Initialize|初始化|初始化|初期化
Save JSON|保存 JSON|儲存 JSON|JSON を保存
Load JSON|加载 JSON|載入 JSON|JSON を読み込む
Bone Collections|骨骼集合|骨骼集合|ボーンコレクション
Fix Eye Pair|修复双眼映射|修復雙眼對應|両目の割り当てを修正
Limit Skin Weights|限制蒙皮权重|限制蒙皮權重|スキンウェイトを制限
Constrained|受约束|受約束|コンストレイント適用中
Linked|已链接|已連結|リンク済み
Reset|重置|重設|リセット
Mirror|镜像|鏡像|ミラー
Body Macros|身体宏控件|身體巨集控制|体のマクロ
Finger Macros|手指宏控件|手指巨集控制|指のマクロ
Keying|关键帧|關鍵影格|キー設定
Additive NLA|NLA 叠加|NLA 疊加|加算 NLA
Sync from Pose to populate muscles|从姿势同步以填充肌肉列表|從姿勢同步以填入肌肉清單|ポーズから同期してマッスル一覧を表示
Assign a slotted Action|指定含槽位的动作|指定含插槽的動作|スロット付きアクションを割り当てる
Root Motion preview active|根运动预览已启用|根運動預覽已啟用|ルートモーションをプレビュー中
Restore Original|恢复原动作|還原原動作|元のアクションに戻す
Using scene preview range|使用场景预览范围|使用場景預覽範圍|シーンのプレビュー範囲を使用中
Disable Root and IK in the Unity Avatar Mask|在 Unity Avatar Mask 中关闭 Root 和 IK|在 Unity Avatar Mask 中關閉 Root 和 IK|Unity Avatar Mask の Root と IK を無効にする
Bake Into Pose|烘焙到姿势|烘焙至姿勢|ポーズにベイク
Based Upon|基于|基於|基準
Preview Root Motion|预览根运动|預覽根運動|ルートモーションをプレビュー
Not evaluated|未评估|尚未評估|未評価
(deleted)|（已删除）|（已刪除）|（削除済み）
Retarget Checked|重定向勾选项|重新定位勾選項目|チェックした項目をリターゲット
Import Checked|导入勾选项|匯入勾選項目|チェックした項目をインポート
Export Checked|导出勾选项|匯出勾選項目|チェックした項目をエクスポート
Hide Overlay|隐藏叠加层|隱藏覆疊|オーバーレイを非表示
Show Overlay|显示叠加层|顯示覆疊|オーバーレイを表示
Parameters|参数|參數|パラメーター
Presets|预设|預設|プリセット
GREEN|良好|良好|良好
YELLOW|注意|注意|注意
RED|较差|較差|不良
Follow Blender Language|跟随 Blender 语言|跟隨 Blender 語言|Blender の言語に従う
English|英语|英語|英語
Simplified Chinese|简体中文|簡體中文|簡体字中国語
Traditional Chinese|繁体中文|繁體中文|繁体字中国語
Japanese|日语|日語|日本語
Language|语言|語言|言語
Use the language selected in Blender Preferences|使用 Blender 偏好设置所选的语言|使用 Blender 偏好設定所選的語言|Blender のプリファレンスで選択した言語を使う
Use English for this extension|此扩展使用英语|此擴充功能使用英語|この拡張機能に英語を使う
Use Simplified Chinese for this extension|此扩展使用简体中文|此擴充功能使用簡體中文|この拡張機能に簡体字中国語を使う
Use Traditional Chinese for this extension|此扩展使用繁体中文|此擴充功能使用繁體中文|この拡張機能に繁体字中国語を使う
Use Japanese for this extension|此扩展使用日语|此擴充功能使用日語|この拡張機能に日本語を使う
Unity HUD: Click to select · Right-click to bind active bone · Shift+right-click to mirror|Unity HUD：单击选择 · 右键绑定活动骨骼 · Shift+右键镜像绑定|Unity HUD：點按選取 · 按右鍵繫結作用中骨骼 · Shift+右鍵鏡像繫結|Unity HUD：クリックで選択 · 右クリックでアクティブボーンを割り当て · Shift+右クリックでミラー
{mapped}/{total}|{mapped}/{total}|{mapped}/{total}|{mapped}/{total}
{slot} · {count} curves|{slot} · {count} 条曲线|{slot} · {count} 條曲線|{slot} · カーブ {count} 本
{profile} · {clip_type}|{profile} · {clip_type}|{profile} · {clip_type}|{profile} · {clip_type}
T-Pose Snapshot ({count} bones)|T 姿势快照（{count} 根骨骼）|T 姿勢快照（{count} 根骨骼）|T ポーズスナップショット（ボーン {count} 本）
Inspector (Read-Only · {reason})|检查器（只读 · {reason}）|檢查器（唯讀 · {reason}）|インスペクター（読み取り専用 · {reason}）
{over} over limit, {near} near limit|{over} 项超出限制，{near} 项接近限制|{over} 項超出限制，{near} 項接近限制|可動域超過 {over} 件、上限付近 {near} 件
{muscle}: {value:+.2f}|{muscle}：{value:+.2f}|{muscle}：{value:+.2f}|{muscle}：{value:+.2f}
{muscle} ({angle:.1f}°)|{muscle}（{angle:.1f}°）|{muscle}（{angle:.1f}°）|{muscle}（{angle:.1f}°）
Action: {name}|动作：{name}|動作：{name}|アクション：{name}
{metric}: {value:.3f} · {status}|{metric}：{value:.3f} · {status}|{metric}：{value:.3f} · {status}|{metric}：{value:.3f} · {status}
Unity Humanoid  /  {tab}|Unity 人形  /  {tab}|Unity 人形  /  {tab}|Unity ヒューマノイド  /  {tab}
Missing required binding: {human}|缺少必需绑定：{human}|缺少必需繫結：{human}|必須の割り当てがありません：{human}
{human} is bound to a missing rig bone: {name}|{human} 绑定的骨架骨骼不存在：{name}|{human} 繫結的骨架骨骼不存在：{name}|{human} の割り当て先ボーンが見つかりません：{name}
Rig bone has multiple Humanoid bindings: {name}|骨架骨骼有人形多重绑定：{name}|骨架骨骼有人形多重繫結：{name}|リグのボーンに複数のヒューマノイド割り当てがあります：{name}
{human} ({bone}) must descend from {ancestor} ({parent})|{human}（{bone}）必须是 {ancestor}（{parent}）的后代|{human}（{bone}）必須是 {ancestor}（{parent}）的後代|{human}（{bone}）は {ancestor}（{parent}）の子孫ボーンである必要があります
Rig bone does not exist: {detail}|骨架骨骼不存在：{detail}|骨架骨骼不存在：{detail}|リグのボーンが存在しません：{detail}
{human} is bound to non-anatomical bone "{bone}"|{human} 绑定到了非解剖骨骼“{bone}”|{human} 繫結至非解剖骨骼「{bone}」|{human} が人体構造外のボーン「{bone}」に割り当てられています
Zero-length bone: {name}|零长度骨骼：{name}|零長度骨骼：{name}|長さがゼロのボーン：{name}
{mesh}: {count} vertices exceed 4 bone weights (max {maximum})|{mesh}：{count} 个顶点受超过 4 根骨骼影响（最多 {maximum} 根）|{mesh}：{count} 個頂點受超過 4 根骨骼影響（最多 {maximum} 根）|{mesh}：{count} 頂点でボーンウェイトが 4 本を超えています（最大 {maximum} 本）
{name}: non-unit scale {scale}|{name}：非单位缩放 {scale}|{name}：非單位縮放 {scale}|{name}：スケールが 1 ではありません {scale}
Object: {name}|物体：{name}|物件：{name}|オブジェクト：{name}
Virtual T-pose snapshot active|虚拟 T 姿势快照已启用|虛擬 T 姿勢快照已啟用|仮想 T ポーズスナップショットが有効です
No active virtual T-pose snapshot; check calibration for A-pose rigs|未启用虚拟 T 姿势快照，请检查 A 姿势骨架的校准|未啟用虛擬 T 姿勢快照，請檢查 A 姿勢骨架的校正|有効な仮想 T ポーズスナップショットがありません。A ポーズのリグはキャリブレーションを確認してください
{type} constraint on {bone}|{bone} 上的 {type} 约束|{bone} 上的 {type} 約束|{bone} の {type} コンストレイント
IK from {bone} also controls {chain}|{bone} 的 IK 还控制 {chain}|{bone} 的 IK 也控制 {chain}|{bone} の IK は {chain} も制御します
Bone driver {path}|骨骼驱动器 {path}|骨骼驅動器 {path}|ボーンドライバー {path}
ShapeKey driver {path}|形态键驱动器 {path}|形態鍵驅動器 {path}|シェイプキードライバー {path}
The rig already has an active Action|骨架已有活动动作|骨架已有作用中動作|リグにはすでにアクティブアクションがあります
The rig already has NLA strips|骨架已有 NLA 片段|骨架已有 NLA 片段|リグにはすでに NLA ストリップがあります
"""

_ROWS += """\
Imported 0, failed 0 (no .anim files found)|已导入 0 个，失败 0 个（未找到 .anim 文件）|已匯入 0 個，失敗 0 個（找不到 .anim 檔案）|インポート 0 件、失敗 0 件（.anim ファイルが見つかりません）
Select Unity .anim files and a finite start frame|选择 Unity .anim 文件并设置有限的起始帧|選取 Unity .anim 檔案並設定有限的起始影格|Unity .anim ファイルと有限の開始フレームを指定してください
Import conflict on {name}: {details}|{name} 存在导入冲突：{details}|{name} 發生匯入衝突：{details}|{name} のインポートで競合：{details}
 (+{count} more)|（另有 {count} 项）|（另有 {count} 項）|（他 {count} 件）
Select an armature or choose New Source Rig|选择骨架或“新建源骨架”|選取骨架或「新增來源骨架」|アーマチュアまたは「新規ソースリグ」を選択してください
{name}: Unsupported sections skipped: {sections}|{name}：已跳过不支持的段落：{sections}|{name}：已略過不支援的區段：{sections}|{name}：未対応のセクションをスキップ：{sections}
{name}: {error}|{name}：{error}|{name}：{error}|{name}：{error}
Imported {imported}, failed {failed}|已导入 {imported} 个，失败 {failed} 个|已匯入 {imported} 個，失敗 {failed} 個|インポート {imported} 件、失敗 {failed} 件
Select a Unity .anim file to import|选择要导入的 Unity .anim 文件|選取要匯入的 Unity .anim 檔案|インポートする Unity .anim ファイルを選択してください
Select an armature to export|选择要导出的骨架|選取要匯出的骨架|出力するアーマチュアを選択してください
Assign an Action to the armature|为骨架指定动作|為骨架指定動作|アーマチュアにアクションを割り当ててください
Select an armature and a Unity .anim export path|选择骨架及 Unity .anim 导出路径|選取骨架及 Unity .anim 匯出路徑|アーマチュアと Unity .anim の出力先を指定してください
Export this rig once to set a destination|先导出此骨架一次以设置目标路径|先匯出此骨架一次以設定目的地|出力先を設定するため、このリグを一度エクスポートしてください
Re-exported {name}|已重新导出 {name}|已重新匯出 {name}|{name} を再エクスポートしました
Select an existing Unity clip directory|选择现有的 Unity 片段目录|選取現有的 Unity 片段目錄|既存の Unity クリップのフォルダーを選択してください
Select an export directory and a rig with Actions|选择导出目录和带动作的骨架|選取匯出目錄和含動作的骨架|出力フォルダーとアクションのあるリグを選択してください
Exported {exported}, failed {failed}|已导出 {exported} 个，失败 {failed} 个|已匯出 {exported} 個，失敗 {failed} 個|エクスポート {exported} 件、失敗 {failed} 件
The armature has no active Action to push|骨架没有可推送的活动动作|骨架沒有可推送的作用中動作|アーマチュアに NLA へ送れるアクティブアクションがありません
Pushed {count} NLA strips|已推送 {count} 个 NLA 片段|已推送 {count} 個 NLA 片段|NLA ストリップを {count} 本追加しました
Mapped {count} Humanoid bones|已映射 {count} 根人形骨骼|已對應 {count} 根人形骨骼|ヒューマノイドボーンを {count} 本割り当てました
Select a mapping file|选择映射文件|選取對應檔案|マッピングファイルを選択してください
Mapped {count} bones|已映射 {count} 根骨骼|已對應 {count} 根骨骼|ボーンを {count} 本割り当てました
{count} unmatched: {bindings}|{count} 项未匹配：{bindings}|{count} 項未配對：{bindings}|未一致 {count} 件：{bindings}
{count} missing required: {bindings}|缺少 {count} 项必需的绑定：{bindings}|缺少 {count} 項必需的繫結：{bindings}|必須の割り当てが {count} 件不足：{bindings}
{count} hierarchy issues: {issues}|{count} 项层级问题：{issues}|{count} 項階層問題：{issues}|階層の問題 {count} 件：{issues}
No Humanoid bindings in the metadata match the active armature|元数据中的人形绑定均与活动骨架不匹配|中繼資料中的人形繫結均與作用中骨架不相符|メタデータにアクティブなアーマチュアと一致する割り当てがありません
Suspicious Humanoid bindings ({bindings})|可疑的人形绑定（{bindings}）|可疑的人形繫結（{bindings}）|確認が必要なヒューマノイド割り当て（{bindings}）
Drop Unity .anim, .ht or .meta files|拖放 Unity .anim、.ht 或 .meta 文件|拖放 Unity .anim、.ht 或 .meta 檔案|Unity の .anim、.ht、.meta ファイルをドロップしてください
Read-only Inspector: mapped Humanoid bones are constrained or driven|只读检查器：映射的人形骨骼受约束或驱动|唯讀檢查器：對應的人形骨骼受到約束或驅動|読み取り専用インスペクター：ボーンにコンストレイントまたはドライバーがあります
Captured {count} bones|已捕获 {count} 根骨骼|已擷取 {count} 根骨骼|ボーンを {count} 本記録しました
The active Action has no unambiguous populated OBJECT slot|活动动作没有唯一可确定且包含曲线的 OBJECT 槽位|作用中動作沒有明確且包含曲線的 OBJECT 插槽|アクティブアクションに特定可能なカーブ付き OBJECT スロットがありません
No single-eye mapping to repair|没有需要修复的单眼映射|沒有需要修復的單眼對應|修正する片目のマッピングがありません
Mapped {human} to {bone}|已将 {human} 映射到 {bone}|已將 {human} 對應至 {bone}|{human} を {bone} に割り当てました
Cleared optional eye bindings because no unused mirrored eye was found|找不到未使用的镜像眼骨，已清除可选眼部绑定|找不到未使用的鏡像眼骨，已清除選用眼部繫結|未使用の対称ボーンが見つからないため、目の割り当てを解除しました
No proxy prefix found on the rig or its invalid bindings|骨架或其无效绑定中没有代理前缀|骨架或其無效繫結中沒有代理前綴|リグや無効な割り当てにプロキシ接頭辞がありません
Limited {repaired} vertices; skipped {skipped}|已限制 {repaired} 个顶点，跳过 {skipped} 个|已限制 {repaired} 個頂點，略過 {skipped} 個|{repaired} 頂点を制限し、{skipped} 頂点をスキップしました
Choose a Unity Humanoid slot|选择一个 Unity 人形槽位|選取一個 Unity 人形插槽|Unity ヒューマノイドスロットを選択してください
Select an active rig bone first|请先选中活动骨架骨骼|請先選取作用中的骨架骨骼|先にリグのアクティブボーンを選択してください
The active bone has no mirrored counterpart|活动骨骼没有对应的镜像骨骼|作用中骨骼沒有對應的鏡像骨骼|アクティブボーンに対応する対称ボーンがありません
Enter Pose or Edit Mode to select a mapped bone|进入姿势模式或编辑模式以选择已映射骨骼|進入姿勢模式或編輯模式以選取已對應骨骼|ポーズモードまたは編集モードで割り当て済みボーンを選択してください
This slot has no existing rig bone|该槽位没有对应的现有骨骼|此插槽沒有對應的現有骨骼|このスロットに既存のリグボーンが割り当てられていません
Choose a Unity clip folder first|请先选择 Unity 片段文件夹|請先選取 Unity 片段資料夾|先に Unity クリップのフォルダーを選択してください
Check actions and choose an export folder or source rig|勾选动作并选择导出文件夹或源骨架|勾選動作並選取匯出資料夾或來源骨架|アクションにチェックを入れ、出力フォルダーまたはソースリグを選択してください
Completed {completed} of {total} checked actions|已完成 {completed}/{total} 个勾选的动作|已完成 {completed}/{total} 個勾選的動作|チェックした {total} 件のうち {completed} 件が完了しました
Choose a different source armature|选择另一个源骨架|選取另一個來源骨架|別のソースアーマチュアを選択してください
{name} → {target}: {error}|{name} → {target}：{error}|{name} → {target}：{error}|{name} → {target}：{error}
Created {created} of {actions} × {targets} retargeted Actions|已创建 {created} 个重定向动作，共 {actions} × {targets} 个|已建立 {created} 個重新定位動作，共 {actions} × {targets} 個|{actions} × {targets} 件のうち {created} 件をリターゲットしました
Locked {intervals} intervals ({count} contact samples)|已锁定 {intervals} 个区间（{count} 个接触采样）|已鎖定 {intervals} 個區間（{count} 個接觸取樣）|{intervals} 区間をロックしました（接地サンプル {count} 件）
Disable Root and IK in the Unity Avatar Mask for Additive Tracks|叠加轨道需在 Unity Avatar Mask 中关闭 Root 和 IK|疊加軌道需在 Unity Avatar Mask 中關閉 Root 和 IK|加算トラックでは Unity Avatar Mask の Root と IK を無効にしてください
No AnimationClip mapping found in Unity YAML|Unity YAML 中未找到 AnimationClip 映射|Unity YAML 中找不到 AnimationClip 對應|Unity YAML に AnimationClip マッピングが見つかりません
The Action has no matching OBJECT slot for the armature|动作中没有与骨架匹配的 OBJECT 槽位|動作中沒有與骨架相符的 OBJECT 插槽|アーマチュアに対応する OBJECT スロットがありません
NLA strip start must be finite|NLA 片段开始帧必须为有限值|NLA 片段開始影格必須為有限值|NLA ストリップの開始フレームには有限値が必要です
Exit NLA Tweak Mode before pushing an Action|推送动作前请退出 NLA 调整模式|推送動作前請退出 NLA 調整模式|アクションを送る前に NLA 編集モードを終了してください
Unknown bone color mode or solo group|未知的骨骼颜色模式或独显分组|未知的骨骼色彩模式或獨顯群組|不明なボーンカラーモードまたはソログループです
Unity Humanoid already exists below another root|Unity Humanoid 已存在于另一个根集合下|Unity Humanoid 已存在於另一個根集合下|Unity Humanoid は既に別のルートの下にあります
A Humanoid group name is already in use outside Unity Humanoid|人形分组名称已在 Unity Humanoid 之外使用|人形群組名稱已在 Unity Humanoid 之外使用|グループ名が Unity Humanoid の外で既に使われています
Only Legacy and Generic clips are supported|仅支持 Legacy 和 Generic 片段|僅支援 Legacy 與 Generic 片段|Legacy と Generic のクリップに対応しています
The animation frame rate must be positive and finite|动画帧率必须为有限正数|動畫影格率必須為有限正數|アニメーションの FPS には有限の正の値が必要です
Unknown export evaluation mode {mode!r}|未知的导出求值模式 {mode!r}|未知的匯出求值模式 {mode!r}|不明な出力評価モード {mode!r}
Humanoid sync requires Hips mapped to an existing rig bone|人形同步要求将髋部映射到现有骨骼|人形同步要求將髖部對應至現有骨骼|ヒューマノイド同期には Hips の割り当てが必要です
Expected a Humanoid clip|需要人形片段|需要人形片段|ヒューマノイドクリップが必要です
No matching OBJECT slot on the active Action|活动动作中没有匹配的 OBJECT 槽位|作用中動作中沒有相符的 OBJECT 插槽|アクティブアクションに対応する OBJECT スロットがありません
Expected one keyframe channelbag for the active OBJECT slot|活动的 OBJECT 槽位应恰有一个关键帧通道包|作用中的 OBJECT 插槽應恰有一個關鍵影格通道包|OBJECT スロットにキーフレームチャンネルバッグが 1 つ必要です
Disable Root Motion Preview before editing the clip|编辑片段前请关闭根运动预览|編輯片段前請關閉根運動預覽|編集前にルートモーションプレビューを無効にしてください
Use PIN_RANGE for hand pins or AUTO_STANCE for feet|使用 PIN_RANGE 固定手部，或用 AUTO_STANCE 锁定脚部|使用 PIN_RANGE 固定手部，或用 AUTO_STANCE 鎖定腳部|手には PIN_RANGE、足には AUTO_STANCE を使用してください
Pin range does not overlap the clip|固定范围与片段不重叠|固定範圍與片段未重疊|固定範囲がクリップと重なっていません
Select an armature with an active slotted action|选择有活动槽位动作的骨架|選取有作用中插槽動作的骨架|アクティブなスロット付きアクションがあるアーマチュアを選択してください
Exit NLA Tweak Mode before previewing root motion|预览根运动前请退出 NLA 调整模式|預覽根運動前請退出 NLA 調整模式|ルートモーションをプレビューする前に NLA 編集モードを終了してください
Original preview slot no longer exists|原始预览槽位已不存在|原始預覽插槽已不存在|プレビュー元のスロットが存在しません
No matching source OBJECT slot|没有匹配的源 OBJECT 槽位|沒有相符的來源 OBJECT 插槽|対応するソース OBJECT スロットがありません
Exit NLA Tweak Mode before baking constraints|烘焙约束前请退出 NLA 调整模式|烘焙約束前請退出 NLA 調整模式|ベイク前に NLA 編集モードを終了してください
No evaluated pose to bake|没有可烘焙的求值后姿势|沒有可烘焙的求值後姿勢|ベイクできる評価済みポーズがありません
Choose a different target armature|选择另一个目标骨架|選取另一個目標骨架|別のターゲットアーマチュアを選択してください
Expected an armature object|需要骨架物体|需要骨架物件|アーマチュアオブジェクトが必要です
HUD target must be larger than its border|HUD 目标必须大于边框|HUD 目標必須大於邊框|HUD の描画領域は枠より大きい必要があります
Could not leave the current mode to build the source rig|无法退出当前模式来构建源骨架|無法退出目前模式以建立來源骨架|ソースリグの作成に必要なモード変更に失敗しました
Could not enter Edit Mode to build the source rig|无法进入编辑模式来构建源骨架|無法進入編輯模式以建立來源骨架|ソースリグの作成に必要な編集モードに切り替えられませんでした
Overlay target dimensions must be positive|叠加层的目标尺寸必须为正数|覆疊的目標尺寸必須為正數|オーバーレイの描画寸法には正の値が必要です
Workbench is read-only while mapped bones are constrained or driven|映射骨骼受约束或驱动时，工作台为只读|對應骨骼受約束或驅動時，工作台為唯讀|割り当て済みボーンが制約または駆動されている間、作業台は読み取り専用です
No mapped bones match the keying scope|关键帧范围内没有匹配的已映射骨骼|關鍵影格範圍內沒有相符的已對應骨骼|キーの対象範囲に対応する割り当て済みボーンがありません
Exit NLA Tweak Mode before adding a correction|添加修正前请退出 NLA 调整模式|新增修正前請退出 NLA 調整模式|補正を追加する前に NLA 編集モードを終了してください
The Action clip has no Humanoid muscle or motion curves.|Action 片段没有人形肌肉或运动曲线。|Action 片段沒有人形肌肉或運動曲線。|Action クリップにマッスルまたはモーションカーブがありません。
The FX clip has no active BlendShape curves.|FX 片段没有活动的混合形状曲线。|FX 片段沒有作用中的混合形狀曲線。|FX クリップに有効なブレンドシェイプカーブがありません。
Routed float curve {attribute!r} at {path!r} (class ID {class_id}) to FX.|已将 {path!r} 上的浮点曲线 {attribute!r}（类 ID {class_id}）分配到 FX。|已將 {path!r} 上的浮點曲線 {attribute!r}（類別 ID {class_id}）分配至 FX。|{path!r} のカーブ {attribute!r}（クラス ID {class_id}）を FX に振り分けました。
Expected a JSON preset with a bone_map of human names to rig bone names|需要包含人形名称到骨架骨骼名称映射 bone_map 的 JSON 预设|需要包含人形名稱至骨架骨骼名稱對應 bone_map 的 JSON 預設|ヒューマノイド名とリグのボーン名を結ぶ bone_map を含む JSON プリセットが必要です
Loop|循环|循環|ループ
Loop Orientation|循环朝向|循環朝向|ループの向き
Loop Position Y|循环 Y 位置|循環 Y 位置|ループの Y 位置
Loop Position Xz|循环 XZ 位置|循環 XZ 位置|ループの XZ 位置
"""


_ROWS += """\
Import a Unity .anim as an Action, NLA strip, or onto a new source rig.|将 Unity .anim 导入为动作、NLA 片段或导入到新源骨架。|將 Unity .anim 匯入為動作、NLA 片段或匯入至新來源骨架。|Unity .anim をアクション、NLA ストリップ、または新規ソースリグにインポートします。
Export the active armature's Action as a Unity .anim.|将活动骨架的动作导出为 Unity .anim。|將作用中骨架的動作匯出為 Unity .anim。|アクティブなアーマチュアのアクションを Unity .anim に出力します。
Export the current Action to this rig's last successful destination.|将当前动作导出到此骨架上次成功使用的路径。|將目前動作匯出至此骨架上次成功使用的路徑。|現在のアクションをこのリグの直近の出力先へ再出力します。
Import all Unity .anim files in a directory.|导入目录中的所有 Unity .anim 文件。|匯入目錄中所有 Unity .anim 檔案。|ディレクトリ内の Unity .anim ファイルをすべてインポートします。
Export a rig's active and NLA Actions as Unity .anim files.|将骨架的活动动作及 NLA 动作导出为 Unity .anim 文件。|將骨架的作用中動作及 NLA 動作匯出為 Unity .anim 檔案。|リグのアクティブアクションと NLA アクションを Unity .anim に出力します。
Push the active Unity Action and its linked ShapeKeys to NLA.|将活动 Unity 动作及其关联的形态键推送到 NLA。|將作用中 Unity 動作及關聯的形態鍵推送至 NLA。|アクティブな Unity アクションと関連するシェイプキーを NLA に送ります。
Map Humanoid bones by name and hierarchy.|按名称和层级映射人形骨骼。|依名稱與階層對應人形骨骼。|名前と階層に基づいてヒューマノイドボーンを割り当てます。
Load a Humanoid mapping from a Unity template, FBX metadata or package.|从 Unity 模板、FBX 元数据或资源包加载人形映射。|從 Unity 範本、FBX 中繼資料或資源套件載入人形對應。|Unity テンプレート、FBX メタデータ、またはパッケージからマッピングを読み込みます。
Import avatar bindings before importing any clips dropped with them.|先导入 Avatar 绑定，再导入一同拖放的片段。|先匯入 Avatar 繫結，再匯入一同拖放的片段。|同時にドロップしたクリップより先に Avatar の割り当てを読み込みます。
Write the active rig's mapping as a Unity HumanTemplate.|将活动骨架的映射写为 Unity HumanTemplate。|將作用中骨架的對應寫為 Unity HumanTemplate。|アクティブリグのマッピングを Unity HumanTemplate として保存します。
Save the active rig's Humanoid mapping as JSON.|将活动骨架的人形映射保存为 JSON。|將作用中骨架的人形對應儲存為 JSON。|アクティブリグのヒューマノイドマッピングを JSON で保存します。
Load a JSON Humanoid mapping preset into the active rig.|将 JSON 人形映射预设加载到活动骨架。|將 JSON 人形對應預設載入作用中骨架。|JSON のヒューマノイドマッピングプリセットをアクティブリグに読み込みます。
Clear the active armature's bindings, leaving editable rows.|清除活动骨架的绑定并保留可编辑行。|清除作用中骨架的繫結並保留可編輯列。|アクティブなアーマチュアの割り当てを解除し、編集用の行を残します。
Preview an estimated T-pose for manual refinement before freezing.|预览估算的 T 姿势，以便冻结前手动微调。|預覽估算的 T 姿勢，以便凍結前手動微調。|推定した T ポーズをプレビューし、固定する前に手動で調整します。
Use the currently evaluated pose as the virtual T-pose.|将当前求值后的姿势用作虚拟 T 姿势。|將目前求值後的姿勢用作虛擬 T 姿勢。|現在の評価済みポーズを仮想 T ポーズとして使います。
Discard the saved T-pose and resume normal calibration.|丢弃已保存的 T 姿势并恢复常规校准。|捨棄已儲存的 T 姿勢並恢復一般校正。|保存した T ポーズを破棄し、通常のキャリブレーションに戻します。
Read normalized muscles from the current evaluated rig.|从当前求值后的骨架读取归一化肌肉值。|從目前求值後的骨架讀取正規化肌肉值。|現在の評価済みリグから正規化マッスル値を読み取ります。
Clear muscles in the filtered region and reset macro baselines.|清除筛选区域的肌肉值并重置宏基准。|清除篩選區域的肌肉值並重設巨集基準。|絞り込んだ領域のマッスル値をクリアし、マクロの基準値をリセットします。
Reflect the current workbench muscles across the sagittal plane.|将当前工作台肌肉值沿矢状面镜像。|將目前工作台肌肉值沿矢狀面鏡像。|作業台のマッスルを矢状面を基準に左右反転します。
Key mapped rotations at the current frame.|在当前帧为已映射骨骼的旋转插入关键帧。|在目前影格為已對應骨骼的旋轉插入關鍵影格。|現在のフレームで割り当て済みボーンの回転にキーを挿入します。
Layer the workbench pose as a multiplicative rotation correction.|将工作台姿势作为乘法旋转修正层叠加。|將工作台姿勢作為乘法旋轉修正圖層疊加。|作業台のポーズを乗算回転補正として重ねます。
Scan the rig and its skinned meshes once; retain diagnostics for the panel.|扫描骨架和蒙皮网格，并保存诊断结果供面板显示。|掃描骨架和蒙皮網格，並保留診斷結果供面板顯示。|リグとスキンメッシュを一度スキャンし、診断結果をパネルに保持します。
Refresh mapping, Action slot and skinned-mesh diagnostics.|刷新映射、动作槽位以及蒙皮网格诊断。|重新整理對應、動作插槽及蒙皮網格診斷。|マッピング、アクションスロット、スキンメッシュの診断を更新します。
Bind a populated, unambiguous OBJECT slot to the current rig.|为当前骨架绑定唯一可确定且包含曲线的 OBJECT 槽位。|為目前骨架繫結可明確判定且包含曲線的 OBJECT 插槽。|特定できるカーブ付き OBJECT スロットを現在のリグに割り当てます。
Complete a mirrored eye pair or remove the lone optional eye binding.|补齐镜像眼部绑定，或移除孤立的可选眼部绑定。|補齊鏡像眼部繫結，或移除單獨的選用眼部繫結。|対称な目の割り当てを補うか、片目だけの任意の割り当てを解除します。
Repair prefixed bindings when the unprefixed bone exists on the rig.|当骨架中存在无前缀的骨骼时，修复带前缀的绑定。|骨架中有無前綴的骨骼時，修復帶前綴的繫結。|リグに接頭辞なしのボーンがある場合、接頭辞付きの割り当てを修正します。
Keep the four strongest deform influences per skinned vertex.|每个蒙皮顶点仅保留影响最大的四个变形权重。|每個蒙皮頂點保留影響最大的四個變形權重。|スキン頂点ごとに最も強い 4 つの変形ウェイトを保持します。
Bind the active bone, or its opposite-side counterpart with Shift.|绑定活动骨骼，按住 Shift 则绑定另一侧的对应骨骼。|繫結作用中骨骼，按住 Shift 則繫結另一側的對應骨骼。|アクティブボーンを割り当てます。Shift を押すと反対側のボーンを割り当てます。
Reveal and select the mapped bone in Pose or Edit Mode.|在姿势或编辑模式下显示并选中已映射的骨骼。|在姿勢或編輯模式中顯示並選取已對應的骨骼。|ポーズモードまたは編集モードで割り当て済みボーンを表示して選択します。
Show or hide the active rig's 3D diagnostic overlay.|显示或隐藏活动骨架的 3D 诊断叠加层。|顯示或隱藏作用中骨架的 3D 診斷覆疊。|アクティブリグの 3D 診断オーバーレイを表示または非表示にします。
Refresh membership, colors and solo flags in the Unity Humanoid collection tree.|刷新 Unity Humanoid 集合树的成员、颜色与独显标志。|重新整理 Unity Humanoid 集合樹的成員、色彩與獨顯旗標。|Unity Humanoid コレクションツリーの所属、色、ソロ設定を更新します。
List object actions by name and retain checkbox choices on refresh.|按名称列出物体动作，并在刷新时保留勾选项。|依名稱列出物件動作，並在重新整理時保留勾選項目。|オブジェクトアクションを名前順に並べ、更新時にチェック状態を保持します。
Select all queue entries, or clear all when already selected.|勾选全部队列项，或在全部已勾选时取消勾选。|勾選所有佇列項目，若已全選則取消勾選。|すべてのキュー項目を選択し、全選択済みなら解除します。
Retarget or export the checked object actions without changing queue membership.|重定向或导出已勾选的物体动作，保留队列项。|重新定位或匯出已勾選的物件動作，保留佇列項目。|キューの項目を保ったままチェック済みアクションをリターゲットまたは出力します。
Transfer the source rig's active Action to this armature.|将源骨架的活动动作传递到此骨架。|將來源骨架的作用中動作傳遞至此骨架。|ソースリグのアクティブアクションをこのアーマチュアに転送します。
Transfer the chosen source Actions to each target armature.|将选定的源动作传递到每个目标骨架。|將選取的來源動作傳遞至每個目標骨架。|選択したソースアクションを各ターゲットアーマチュアに転送します。
Lock detected stance intervals or a specified frame range in world space.|在世界空间中锁定检测到的支撑区间或指定帧范围。|在世界空間鎖定偵測到的支撐區間或指定影格範圍。|検出した接地期間または指定したフレーム範囲をワールド空間で固定します。
Pin the scene preview range, or the range specified in Locomotion Tools.|固定场景预览范围，或移动工具中指定的范围。|固定場景預覽範圍或移動工具指定的範圍。|シーンのプレビュー範囲または移動ツールで指定した範囲を固定します。
Toggle a disposable projected action, leaving the authored clip intact.|切换临时投影动作，保留原始片段。|切換暫時投影動作，保留原始片段。|元のクリップを保持したまま、一時的な投影アクションに切り替えます。
Measure and cache loop scores for the active action.|测量并缓存活动动作的循环评分。|測量並快取作用中動作的循環評分。|アクティブアクションのループスコアを測定して保持します。
Distribute the endpoint difference across the clip in muscle space.|在肌肉空间中将端点差异分摊到整个片段。|在肌肉空間中將端點差異分散至整個片段。|マッスル空間で始点と終点の差をクリップ全体に分散します。
Switch the active HUD tab or hide it.|切换活动 HUD 选项卡或将其隐藏。|切換作用中的 HUD 分頁或將其隱藏。|HUD のタブを切り替えるか非表示にします。
{name}: UpperChest is unmapped; omitting UpperChestTDOF channels|{name}：未映射上胸部，已省略 UpperChestTDOF 通道|{name}：未對應上胸部，已省略 UpperChestTDOF 通道|{name}：上胸の割り当てがないため UpperChestTDOF チャンネルを省略します
Type pending import|导入后确定类型|匯入後確定類型|インポート時にタイプが確定
{count} clips selected|已选择 {count} 个片段|已選取 {count} 個片段|{count} 件のクリップを選択中
{name} · {kind}|{name} · {kind}|{name} · {kind}|{name} · {kind}
 · {rate:g} FPS| · {rate:g} FPS| · {rate:g} FPS| · {rate:g} FPS
AnimationClip preview unavailable|无法预览 AnimationClip|無法預覽 AnimationClip|AnimationClip をプレビューできません
Handle joint clicks and leave the rest of the viewport interactive.|处理关节点击，同时保持视口其余区域可交互。|處理關節點擊，同時保留視埠其餘區域的互動。|関節のクリックを処理し、ビューポートのその他の部分は通常どおり操作できます。
Show or hide the HUD while retaining the rig's configured tab.|显示或隐藏 HUD，同时保留骨架配置的选项卡。|顯示或隱藏 HUD，同時保留骨架設定的分頁。|リグに設定されたタブを維持して HUD を表示または非表示にします。
filepath|文件路径|檔案路徑|ファイルパス
directory|目录|目錄|ディレクトリ
human_bone|人形骨骼|人形骨骼|ヒューマノイドボーン
mode|模式|模式|モード
lock_left|锁定左侧|鎖定左側|左をロック
lock_right|锁定右侧|鎖定右側|右をロック
lock_rotation|锁定旋转|鎖定旋轉|回転をロック
pin_start|固定起始帧|固定起始影格|固定の開始
pin_end|固定结束帧|固定結束影格|固定の終了
soft_zone|柔性区间|柔性區間|ソフトゾーン
max_stretch|拉伸上限|拉伸上限|伸長上限
stretch_mode|拉伸模式|拉伸模式|伸長モード
blend_frames|混合帧数|混合影格數|ブレンドフレーム数
timeline_additive_warn|提示 Timeline 叠加设置|提示 Timeline 疊加設定|Timeline の加算設定を通知
enabled|启用|啟用|有効
tab|选项卡|分頁|タブ
"""

# Anatomical labels use Unity's canonical bone and channel names as message IDs.
_BONES = {
    'Hips': ('髋部', '髖部', '腰'),
    'Spine': ('脊柱', '脊柱', '脊椎'),
    'Chest': ('胸部', '胸部', '胸'),
    'UpperChest': ('上胸部', '上胸部', '上胸'),
    'Neck': ('颈部', '頸部', '首'),
    'Head': ('头部', '頭部', '頭'),
    'Jaw': ('下颌', '下顎', '顎'),
}
_LIMBS = {
    'Upper Leg': ('大腿', '大腿', '太もも'),
    'Lower Leg': ('小腿', '小腿', 'すね'),
    'Foot': ('足部', '足部', '足'),
    'Toes': ('脚趾', '腳趾', '足指'),
    'Shoulder': ('肩部', '肩部', '肩'),
    'Upper Arm': ('上臂', '上臂', '上腕'),
    'Lower Arm': ('前臂', '前臂', '前腕'),
    'Hand': ('手', '手', '手'),
    'Eye': ('眼睛', '眼睛', '目'),
}
_FINGERS = {
    'Thumb': ('拇指', '拇指', '親指'),
    'Index': ('食指', '食指', '人差し指'),
    'Middle': ('中指', '中指', '中指'),
    'Ring': ('无名指', '無名指', '薬指'),
    'Little': ('小指', '小指', '小指'),
}
_AXES = {
    'Front-Back': ('前后摆动', '前後擺動', '前後'),
    'Left-Right': ('左右摆动', '左右擺動', '左右'),
    'Twist Left-Right': ('左右扭转', '左右扭轉', '左右のねじれ'),
    'Nod Down-Up': ('上下点头', '上下點頭', 'うなずき'),
    'Tilt Left-Right': ('左右倾斜', '左右傾斜', '左右の傾き'),
    'Turn Left-Right': ('左右转动', '左右轉動', '左右の回転'),
    'Down-Up': ('上下摆动', '上下擺動', '上下'),
    'In-Out': ('内收与外展', '內收與外展', '内外'),
    'Close': ('闭合', '閉合', '閉じる'),
    'Twist In-Out': ('内外扭转', '內外扭轉', '内外のねじれ'),
    'Stretch': ('伸展', '伸展', '伸展'),
    'Up-Down': ('上下摆动', '上下擺動', '上下'),
    'Spread': ('张开', '張開', '開く'),
}


def _combine(*terms: tuple[str, ...], separator: str = '') -> tuple[str, ...]:
    return tuple(separator.join(words) for words in zip(*terms, strict=True))


def _anatomy() -> dict[str, tuple[str, ...]]:
    entries = dict(_BONES)
    muscles = dict(_BONES)
    for side, prefix in (('Left', ('左', '左', '左')), ('Right', ('右', '右', '右'))):
        for name, labels in _LIMBS.items():
            terms = _combine(prefix, labels)
            entries[side + name.replace(' ', '')] = terms
            muscles[f'{side} {name}'] = terms
        muscles[f'{side} Arm'] = _combine(prefix, _LIMBS['Upper Arm'])
        muscles[f'{side} Forearm'] = _combine(prefix, _LIMBS['Lower Arm'])
        for finger, labels in _FINGERS.items():
            hand = _combine(prefix, labels)
            entries[f'{side}Hand.{finger}.Spread'] = _combine(hand, _AXES['Spread'], separator=' ')
            for number, (segment, joint) in enumerate((
                ('Proximal', ('近节', '近節', '基節')),
                ('Intermediate', ('中节', '中節', '中節')),
                ('Distal', ('远节', '遠節', '末節')),
            ), start=1):
                terms = _combine(hand, joint)
                entries[f'{side}{finger}{segment}'] = terms
                entries[f'{side}Hand.{finger}.{number} Stretched'] = _combine(terms, _AXES['Stretch'], separator=' ')
    for bone, terms in muscles.items():
        for axis, labels in _AXES.items():
            entries[f'{bone} {axis}'] = _combine(terms, labels, separator=' ')
    return entries


_rows = _anatomy()
for _line in _ROWS.splitlines():
    _msgid, *_labels = _line.split('|')
    _rows[_msgid] = tuple(_labels)

TRANSLATIONS = {
    locale: {('*', msgid): labels[index] for msgid, labels in _rows.items()}
    for index, locale in enumerate(('zh_HANS', 'zh_HANT', 'ja_JP'))
}
TRANSLATIONS.update({alias: TRANSLATIONS[locale] for alias, locale in _ALIASES.items()})
TRANSLATIONS['en_US'] = {('*', msgid): msgid for msgid in _rows}


def build_translations_dict() -> dict[str, dict[tuple[str, str], str]]:
    """Build isolated dictionaries ready for Blender's translation registration."""
    return {
        locale: {**messages, **{(context, msgid): text for context in _I18N_CONTEXTS
                                for (_, msgid), text in messages.items()}}
        for locale, messages in TRANSLATIONS.items() if locale != 'en_US'
    }


def lookup_translation(locale: str, msgid: str, context: str = '*') -> str:
    """Return a translated message ID, falling back to the original English text."""
    messages = TRANSLATIONS.get(locale, {})
    return messages.get((context, msgid), messages.get(('*', msgid), msgid))


class Message(str):
    """An English diagnostic carrying the template and arguments for UI translation."""

    def __new__(cls, template: str, **values: Any) -> Message:
        message = super().__new__(cls, template.format(**values))
        message.template = template
        message.values = values
        return message

    def __getnewargs_ex__(self) -> tuple[tuple[str], dict[str, Any]]:
        return (self.template,), self.values

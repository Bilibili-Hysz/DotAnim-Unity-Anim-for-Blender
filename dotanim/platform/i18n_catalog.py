# SPDX-License-Identifier: MIT OR GPL-3.0-or-later
"""UI translations and Blender-independent localization helpers."""

from __future__ import annotations

from collections.abc import Mapping

SUPPORTED_LOCALES = ('en_US', 'zh_HANS', 'zh_HANT', 'ja_JP', 'zh_CN', 'zh_TW')
_ALIASES = {'zh_CN': 'zh_HANS', 'zh_TW': 'zh_HANT'}
TranslationCatalog = Mapping[str, Mapping[tuple[str, str], str]]

# English | Simplified Chinese | Traditional Chinese | Japanese
_ROWS = """\
Export Frame Range|导出帧范围|匯出影格範圍|エクスポートするフレーム範囲
Choose which Blender frames to export|选择要导出的 Blender 帧|選擇要匯出的 Blender 影格|エクスポートする Blender のフレームを選択します
Action Range|动作范围|動作範圍|アクション範囲
Export the full Action range|导出完整的动作范围|匯出完整的動作範圍|アクションの全範囲をエクスポートします
Scene Range|场景范围|場景範圍|シーン範囲
Export the scene start and end frames|导出场景起始帧至结束帧|匯出場景起始影格至結束影格|シーンの開始フレームから終了フレームまでをエクスポートします
Preview Range|预览范围|預覽範圍|プレビュー範囲
Export the preview range or fall back to the scene range|导出预览范围，未启用时使用场景范围|匯出預覽範圍，未啟用時使用場景範圍|プレビュー範囲をエクスポートし、無効ならシーン範囲を使用します
Start Clip at 0.0s|片段从 0.0 秒开始|片段從 0.0 秒開始|クリップを 0.0 秒から開始
Shift cropped clip timing to start at 0.0s without moving the character in 3D space|将裁剪后的片段移到 0.0 秒开始，保持角色的三维位置|將裁切後的片段移到 0.0 秒開始，保持角色的三維位置|キャラクターの空間位置を保ったまま、切り出したクリップの開始時刻を 0.0 秒にします
DotAnim: Clear Source Snapshot|DotAnim：清除源快照|DotAnim：清除來源快照|DotAnim：元のスナップショットを消去
Discard the saved original keyframe snapshot and export directly from Blender curves|丢弃保存的原始关键帧快照，直接从 Blender 曲线导出|捨棄儲存的原始關鍵影格快照，直接從 Blender 曲線匯出|保存した元のキーフレームを破棄し、Blender のカーブから直接エクスポートします
Cleared source snapshot; export will solve directly from Blender curves|已清除源快照，导出时将直接从 Blender 曲线求解|已清除來源快照，匯出時將直接從 Blender 曲線求解|元のスナップショットを消去しました。エクスポート時は Blender のカーブから直接計算します
Source Snapshot: Curves|源快照：使用曲线|來源快照：使用曲線|元のスナップショット：カーブを使用
Source Snapshot: Active ({kb:.1f} KB)|源快照：已启用（{kb:.1f} KB）|來源快照：已啟用（{kb:.1f} KB）|元のスナップショット：有効（{kb:.1f} KB）
Source Snapshot: Partial ({kb:.1f} KB)|源快照：部分使用（{kb:.1f} KB）|來源快照：部分使用（{kb:.1f} KB）|元のスナップショット：一部を使用（{kb:.1f} KB）
Unsynced edits · {name}|有未同步的编辑 · {name}|有未同步的編輯 · {name}|未同期の編集 · {name}
Linked · {name}|已关联 · {name}|已連結 · {name}|リンク済み · {name}
Linked|已关联|已連結|リンク済み
Overwrite|覆盖|覆寫|上書き
Overwrite {name}?|覆盖 {name}？|覆寫 {name}？|{name} を上書きしますか？
Quick Re-Export|快速重新导出|快速重新匯出|クイック再エクスポート
Restore Previous Export|恢复上次导出|還原上次匯出|以前のエクスポートを復元
Restore {name} from {time}?|将 {name} 恢复到 {time} 的版本？|將 {name} 還原到 {time} 的版本？|{name} を {time} の版に戻しますか？
Current disk contents are saved as a recoverable backup|当前文件内容将备份，可在之后恢复|目前檔案內容將備份，可在之後還原|現在のファイル内容は復元可能なバックアップに保存されます
The Blender Action keeps its current curves|Blender 动作将保留当前曲线|Blender 動作將保留目前曲線|Blender のアクションのカーブは保持されます
Select an Action slot|请选择动作槽|請選擇動作槽|アクションスロットを選択してください
Choose the original Action to re-export|请选择原始动作以重新导出|請選擇原始動作以重新匯出|元のアクションを選択して再エクスポートしてください
This Action uses a newer clip metadata version|此动作使用更新版本的剪辑元数据|此動作使用較新版本的剪輯中繼資料|このアクションのクリップメタデータは新しいバージョンです
The linked file has changed or has no verified baseline|关联文件已更改或缺少可验证的原始版本|連結檔案已變更或缺少可驗證的原始版本|リンク先のファイルが変更されたか、照合用の記録がありません
Range export exceeds the limit of {count} output keys|范围导出的关键帧数超过上限 {count}|範圍匯出的關鍵幀數超過上限 {count}|範囲エクスポートのキー数が上限 {count} を超えています
Synced · {name}|已同步 · {name}|已同步 · {name}|同期済み · {name}
DotAnim: Restore Previous Export|DotAnim：恢复上次导出|DotAnim：還原上次匯出|DotAnim：前のエクスポートを復元
Restore the previous .anim file from DotAnim backup storage outside Unity Assets|从 Unity Assets 外的 DotAnim 备份中恢复上一版 .anim 文件|從 Unity Assets 外的 DotAnim 備份還原上一版 .anim 檔案|Unity の Assets 外にある DotAnim のバックアップから前の .anim ファイルを復元します
Restored previous {name} — switch back to Unity to auto-reload|已恢复上一版 {name}，切换回 Unity 即可自动重新加载|已還原上一版 {name}，切換回 Unity 即可自動重新載入|前の {name} を復元しました。Unity に戻ると自動で再読み込みします
Could not access the backup folder|无法访问备份文件夹|無法存取備份資料夾|バックアップフォルダーにアクセスできません
Backup storage must be outside Unity Assets and the clip folder|备份必须存储在 Unity Assets 和片段文件夹之外|備份必須儲存在 Unity Assets 與片段資料夾以外|バックアップは Unity の Assets とクリップのフォルダーの外に保存してください
No matching backup is available|找不到匹配的备份|找不到相符的備份|該当するバックアップがありません
Backup checksum verification failed|备份校验和验证失败|備份校驗碼驗證失敗|バックアップのチェックサムが一致しません
Preview Range is disabled. Exporting the Scene Range.|预览范围未启用，将导出场景范围。|預覽範圍未啟用，將匯出場景範圍。|プレビュー範囲が無効のため、シーン範囲をエクスポートします。
Export frame range must be finite and in chronological order|导出帧范围必须为有限值且按时间顺序排列|匯出影格範圍必須為有限值且依時間順序排列|エクスポートするフレーム範囲には有限の値を時系列順に指定してください
Unknown frame range mode {mode!r}|未知的帧范围模式 {mode!r}|未知的影格範圍模式 {mode!r}|不明なフレーム範囲モード {mode!r}
Auto-Map on Import|导入时自动映射|匯入時自動對應|インポート時に自動割り当て
Automatically detect and save Humanoid bone bindings when the active armature has no mapping|当活动骨架没有映射时，自动检测并保存 Humanoid 骨骼绑定|當作用中骨架沒有對應時，自動偵測並儲存 Humanoid 骨骼綁定|アクティブなアーマチュアに割り当てがない場合、Humanoid ボーンの割り当てを自動検出して保存します
Auto-map will bind {count} Humanoid bones on import|导入时将自动绑定 {count} 个 Humanoid 骨骼|匯入時將自動綁定 {count} 個 Humanoid 骨骼|インポート時に {count} 本の Humanoid ボーンを自動で割り当てます
Auto-map is off; map Hips before importing|自动映射已关闭，请在导入前映射 Hips|自動對應已關閉，請在匯入前對應 Hips|自動割り当てはオフです。インポート前に Hips を割り当ててください
Save as Rig Default|保存为骨架默认设置|儲存為骨架預設值|リグの既定値として保存
Save these frame settings as defaults on this armature|将这些帧设置保存为此骨架的默认设置|將這些影格設定儲存為此骨架的預設值|このフレーム設定をアーマチュアの既定値として保存します
Multiple files selected: Fake User is enabled automatically|已选择多个文件，将自动启用伪用户|已選取多個檔案，將自動啟用偽使用者|複数のファイルが選択されているため、フェイクユーザーを自動で有効にします
Imported '{name}' · {keys} keys|已导入“{name}” · {keys} 个关键帧|已匯入「{name}」 · {keys} 個關鍵影格|「{name}」をインポート · キー {keys} 個
Imported {count} clips · {keys} keys|已导入 {count} 个片段 · {keys} 个关键帧|已匯入 {count} 個片段 · {keys} 個關鍵影格|クリップ {count} 件をインポート · キー {keys} 個
Skipped malformed passthrough data in {key}|已跳过 {key} 中格式错误的透传数据|已略過 {key} 中格式錯誤的直通資料|{key} の形式が不正なパススルーデータをスキップしました
Mapped bone scale requires visual Humanoid evaluation.|映射骨骼的缩放需要使用 Humanoid 可视求值。|對應骨骼的縮放需要使用 Humanoid 視覺求值。|割り当てたボーンのスケールには Humanoid のビジュアル評価が必要です。
Cannot Quick Re-Export: original clip had skipped sections ({sections}); use Export to save a new file|无法快速重新导出：原片段有已跳过的区段（{sections}），请使用“导出”保存新文件|無法快速重新匯出：原片段有已略過的區段（{sections}），請使用「匯出」儲存新檔案|元のクリップにスキップしたセクション（{sections}）があるためクイック再エクスポートできません。「エクスポート」で新しいファイルに保存してください
Skipped conflicting transform path '{incoming}' for bone '{bone}' (already bound to '{existing}')|骨骼“{bone}”已绑定到“{existing}”，已跳过冲突的变换路径“{incoming}”|骨骼「{bone}」已綁定至「{existing}」，已略過衝突的變換路徑「{incoming}」|ボーン「{bone}」は「{existing}」に割り当て済みのため、競合するトランスフォームパス「{incoming}」をスキップしました
Shared ShapeKey {name}: kept {first} and preserved {other} as passthrough|共享形态键 {name}：采用 {first}，并将 {other} 保留为透传数据|共用形態鍵 {name}：採用 {first}，並將 {other} 保留為直通資料|共有シェイプキー {name} には {first} を使用し、{other} はパススルーデータとして保持しました
Unity keyframes require time and value|Unity 关键帧必须包含时间和值|Unity 關鍵影格必須包含時間和值|Unity のキーフレームには時刻と値が必要です
Unity AnimationClip serializedVersion must be an integer, got {value!r}|Unity AnimationClip 的 serializedVersion 必须为整数，实际为 {value!r}|Unity AnimationClip 的 serializedVersion 必須為整數，實際為 {value!r}|Unity AnimationClip の serializedVersion は整数である必要があります。指定値は {value!r} です
Unknown Unity AnimationClip serializedVersion {version}. Defaulting to 7.|未知的 Unity AnimationClip serializedVersion {version}，使用默认版本 7。|未知的 Unity AnimationClip serializedVersion {version}，使用預設版本 7。|不明な Unity AnimationClip serializedVersion {version} です。既定のバージョン 7 を使用します。
Missing HumanTemplate m_BoneTemplate dictionary|HumanTemplate 缺少 m_BoneTemplate 字典|HumanTemplate 缺少 m_BoneTemplate 字典|HumanTemplate に m_BoneTemplate 辞書がありません
Expected a block dictionary in m_BoneTemplate|m_BoneTemplate 必须使用块式字典|m_BoneTemplate 必須使用區塊格式的字典|m_BoneTemplate にはブロック形式の辞書が必要です
Unsupported AnimationClip extension: {suffix!r}|不支持的 AnimationClip 文件扩展名：{suffix!r}|不支援的 AnimationClip 副檔名：{suffix!r}|未対応の AnimationClip ファイル拡張子です：{suffix!r}
max_bytes must be a positive integer|max_bytes 必须为正整数|max_bytes 必須為正整數|max_bytes は正の整数である必要があります
Path must be a regular file|路径必须指向普通文件|路徑必須指向一般檔案|パスは通常のファイルを指している必要があります
File exceeds the size limit ({size} > {limit} bytes)|文件超过大小限制（{size} > {limit} 字节）|檔案超過大小限制（{size} > {limit} 位元組）|ファイルがサイズ上限を超えています（{size} > {limit} バイト）
Invalid boolean value: {text!r}|无效的布尔值：{text!r}|無效的布林值：{text!r}|無効な真偽値：{text!r}
Avatar setting {field} must be finite|Avatar 设置 {field} 必须为有限值|Avatar 設定 {field} 必須為有限值|Avatar の設定 {field} は有限値である必要があります
Animation sample rate must be a positive finite number|动画采样率必须为有限正数|動畫取樣率必須為有限正數|アニメーションのサンプルレートは有限の正数である必要があります
Bone mapping names must be valid UTF-8 strings|骨骼映射名称必须是有效的 UTF-8 字符串|骨骼對應名稱必須是有效的 UTF-8 字串|ボーン割り当ての名前は有効な UTF-8 文字列である必要があります
The Action could not be cleared from its target|无法从目标清除动作|無法從目標清除動作|対象からアクションを解除できませんでした
AnimationClip path must be a regular file|AnimationClip 路径必须指向普通文件|AnimationClip 路徑必須指向一般檔案|AnimationClip のパスは通常のファイルを指している必要があります
AnimationClip file exceeds the size limit ({size} > {limit} bytes)|AnimationClip 文件超出大小上限（{size} > {limit} 字节）|AnimationClip 檔案超出大小上限（{size} > {limit} 位元組）|AnimationClip ファイルがサイズ上限を超えています（{size} > {limit} バイト）
Unsupported Unity YAML version: {version}|不支持的 Unity YAML 版本：{version}|不支援的 Unity YAML 版本：{version}|未対応の Unity YAML バージョンです：{version}
Invalid YAML escape: {escape!r}|无效的 YAML 转义序列：{escape!r}|無效的 YAML 跳脫序列：{escape!r}|無効な YAML エスケープシーケンスです：{escape!r}
Invalid quoted YAML string: {text!r}|无效的 YAML 引号字符串：{text!r}|無效的 YAML 引號字串：{text!r}|無効な YAML の引用符付き文字列です：{text!r}
Expected a Unity vector mapping, got {text!r}|需要 Unity 向量映射，实际为 {text!r}|需要 Unity 向量映射，實際為 {text!r}|Unity のベクトルマッピングが必要です。入力は {text!r} です
Missing {axis!r} in Unity vector: {text!r}|Unity 向量缺少 {axis!r} 分量：{text!r}|Unity 向量缺少 {axis!r} 分量：{text!r}|Unity ベクトルに {axis!r} 成分がありません：{text!r}
Unity vector curve at {path!r} requires equal component key counts|路径 {path!r} 的 Unity 向量曲线要求各分量的关键帧数量相同|路徑 {path!r} 的 Unity 向量曲線要求各分量的關鍵影格數量相同|パス {path!r} の Unity ベクトルカーブでは、各成分のキー数が同じである必要があります
Unity vector curve at {path!r} requires matching key times and tangent modes|路径 {path!r} 的 Unity 向量曲线要求各分量的关键帧时间和切线模式一致|路徑 {path!r} 的 Unity 向量曲線要求各分量的關鍵影格時間和切線模式一致|パス {path!r} の Unity ベクトルカーブでは、各成分のキー時刻と接線モードが一致する必要があります
Cannot invert a singular transform|无法对奇异变换求逆|無法對奇異變換求逆|特異な変換は逆変換できません
Unsupported Unity Euler rotation_order: {rotation_order}|不支持的 Unity 欧拉角旋转顺序：{rotation_order}|不支援的 Unity 歐拉角旋轉順序：{rotation_order}|未対応の Unity オイラー回転順序です：{rotation_order}
Transform track {path!r} uses unvalidated m_RotationOrder={rotation_order}; falling back to ZXY (4).|变换轨道 {path!r} 的 m_RotationOrder={rotation_order} 超出范围，改用 ZXY（4）。|變換軌道 {path!r} 的 m_RotationOrder={rotation_order} 超出範圍，改用 ZXY (4)。|トランスフォームトラック {path!r} の m_RotationOrder={rotation_order} は範囲外です。ZXY (4) を使用します。
FPS must be positive and value scale must be nonzero (both finite)|帧率必须为正数，值的缩放系数必须非零，且两者均须为有限值|影格速率必須為正數，值的縮放係數必須非零，且兩者皆須為有限值|FPS は正の数、値のスケール係数はゼロ以外で、いずれも有限値である必要があります
Each Bezier point needs one keyframe type|每个贝塞尔点都必须指定一个关键帧类型|每個貝茲點都必須指定一個關鍵影格類型|各ベジェ点にキーフレームの種類が 1 つ必要です
Calibration needs mapped Hips and unique rig bone names|校准需要映射 Hips 骨骼，且绑定的骨骼名称必须唯一|校準需要對應 Hips 骨骼，且綁定的骨骼名稱必須唯一|キャリブレーションには Hips の割り当てと重複しないリグボーン名が必要です
Cycle in rig parent map at {rig!r}|骨骼 {rig!r} 的父级关系存在循环|骨骼 {rig!r} 的父層關係存在循環|リグの親子関係で {rig!r} に循環があります
Invalid stored Avatar {field}: {error}|保存的 Avatar 字段 {field} 无效：{error}|已儲存的 Avatar 欄位 {field} 無效：{error}|保存済み Avatar の {field} が無効です：{error}
Expected a vector of {size} finite numbers|需要包含 {size} 个有限数值的向量|需要包含 {size} 個有限數值的向量|有限値を {size} 個含むベクトルが必要です
Expected a finite HumanLimit length|HumanLimit 的长度必须为有限值|HumanLimit 的長度必須為有限值|HumanLimit の長さは有限値である必要があります
No humanDescription mapping found in Unity metadata|Unity 元数据中未找到 humanDescription 映射|Unity 中繼資料中找不到 humanDescription 映射|Unity メタデータに humanDescription マッピングがありません
Expected exactly one {key} field in humanDescription|humanDescription 必须恰好包含一个 {key} 字段|humanDescription 必須恰好包含一個 {key} 欄位|humanDescription には {key} フィールドが 1 つだけ必要です
Expected exactly one {key} field in ModelImporter|ModelImporter 必须恰好包含一个 {key} 字段|ModelImporter 必須恰好包含一個 {key} 欄位|ModelImporter には {key} フィールドが 1 つだけ必要です
Written humanDescription does not match the requested Avatar mapping|写入的 humanDescription 与请求的 Avatar 映射不一致|寫入的 humanDescription 與要求的 Avatar 對應不一致|書き込んだ humanDescription が指定した Avatar マッピングと一致しません
Animation keyframe values must be finite|动画关键帧的值必须为有限值|動畫關鍵影格的值必須為有限值|アニメーションのキーフレーム値は有限値である必要があります
Animation export exceeds the sampling limit ({count} samples)|动画导出超出采样上限（{count} 个采样点）|動畫匯出超出取樣上限（{count} 個取樣點）|アニメーションのエクスポートがサンプリング上限（{count} サンプル）を超えました
The Action has no compatible OBJECT slot for the armature|该动作没有与骨架兼容的对象槽|此動作沒有與骨架相容的物件槽|アーマチュアに対応するオブジェクトスロットがアクションにありません
Only files in the {name} user presets folder can be deleted|只能删除 {name} 用户预设文件夹中的文件|只能刪除 {name} 使用者預設資料夾中的檔案|{name} のユーザープリセットフォルダー内のファイルのみ削除できます
Delete the preset file {name}?|删除预设文件 {name}？|刪除預設檔案 {name}？|プリセットファイル {name} を削除しますか？
No usable animation after skipping unsupported sections: {sections}|跳过不支持的段落后没有可用动画：{sections}|略過不支援的區段後沒有可用動畫：{sections}|未対応のセクションをスキップすると使用できるアニメーションがありません：{sections}
The clip has no usable curves, events or passthrough tracks|片段没有可用的曲线、事件或可保留的轨道|片段沒有可用的曲線、事件或可保留的軌道|クリップに使用できるカーブ、イベント、または保持できるトラックがありません
The clip has no animation tracks or events. The existing .anim was kept.|片段没有动画轨道或事件，已保留现有的 .anim 文件。|片段沒有動畫軌道或事件，已保留現有的 .anim 檔案。|クリップにアニメーショントラックやイベントがないため、既存の .anim を保持しました。
Exported clip contains no animation tracks or events.|导出的片段没有动画轨道或事件。|匯出的片段沒有動畫軌道或事件。|エクスポートしたクリップにアニメーショントラックやイベントはありません。
Preserved {count} IK goal tracks; no skeletal pose curves were authored|已保留 {count} 条 IK 目标轨道，未生成骨骼姿势曲线|已保留 {count} 條 IK 目標軌道，未建立骨架姿勢曲線|IK ゴールトラックを {count} 本保持しました。骨格ポーズカーブは作成されていません
Animation timing must be finite ({field})|动画时间参数必须为有限值（{field}）|動畫時間參數必須為有限值（{field}）|アニメーションの時間情報は有限値である必要があります（{field}）
Animation timing is outside the supported Blender frame range|动画时间超出 Blender 支持的帧范围|動畫時間超出 Blender 支援的影格範圍|アニメーションの時間が Blender の対応フレーム範囲外です
Animation import exceeds the sampling limit ({count} samples)|动画导入超出采样上限（{count} 个采样点）|動畫匯入超出取樣上限（{count} 個取樣點）|アニメーションのインポートがサンプリング上限（{count} サンプル）を超えました
No template bones match the active armature ({bindings})|模板中没有与活动骨架匹配的骨骼（{bindings}）|範本中沒有與作用中骨架相符的骨骼（{bindings}）|テンプレートのどのボーンもアクティブなアーマチュアに一致しません（{bindings}）
The Action slot does not belong to the Action|动作槽不属于该动作|動作槽不屬於該動作|アクションスロットがこのアクションに属していません
The armature pose is unavailable in the active view layer|活动视图层中无法访问骨架姿势|作用中視圖層無法存取骨架姿勢|アクティブなビューレイヤーでアーマチュアのポーズを取得できません
The Action slot is incompatible with its target|动作槽与目标不兼容|動作槽與目標不相容|アクションスロットが対象と互換性を持ちません
The Action could not be assigned to its target|无法将动作分配给目标|無法將動作指派給目標|アクションを対象に割り当てられませんでした
Copy Diagnostic Info|复制诊断信息|複製診斷資訊|診断情報をコピー
Copy sanitized support information to the clipboard|将不含隐私信息的诊断内容复制到剪贴板|將不含隱私資訊的診斷內容複製到剪貼簿|個人情報を除いた診断情報をクリップボードにコピーします
Diagnostic info copied to the clipboard.|诊断信息已复制到剪贴板。|診斷資訊已複製到剪貼簿。|診断情報をクリップボードにコピーしました。
Online Manual|在线手册|線上手冊|オンラインマニュアル
Report a Bug|报告问题|回報問題|不具合を報告
Could not access the user presets folder.|无法访问用户预设文件夹。|無法存取使用者預設資料夾。|ユーザープリセットフォルダーにアクセスできませんでした。
Delete Mapping Preset|删除映射预设|刪除對應預設|マッピングプリセットを削除
Delete the selected JSON Humanoid mapping preset.|删除所选的 JSON 人形骨骼映射预设。|刪除所選的 JSON 人形骨架對應預設。|選択した JSON Humanoid マッピングプリセットを削除します。
Select a JSON mapping preset|请选择 JSON 映射预设|請選擇 JSON 對應預設|JSON マッピングプリセットを選択してください
{name} Diagnostics|{name} 诊断信息|{name} 診斷資訊|{name} 診断情報
OS|操作系统|作業系統|OS
Blender Version|Blender 版本|Blender 版本|Blender バージョン
GPU Backend|GPU 后端|GPU 後端|GPU バックエンド
Extension ID|扩展 ID|擴充套件 ID|拡張機能 ID
Extension Name|扩展名称|擴充套件名稱|拡張機能名
Extension Version|扩展版本|擴充套件版本|拡張機能のバージョン
Armature Bone Count|骨架骨骼数|骨架骨骼數|アーマチュアのボーン数
Inferred Rig Type|推断的骨架类型|推斷的骨架類型|推定リグタイプ
Last Error|上次错误|上次錯誤|直近のエラー
File access error|文件访问错误|檔案存取錯誤|ファイルアクセスエラー
Invalid input|无效输入|輸入無效|無効な入力
Operation failed|操作失败|操作失敗|操作に失敗しました
{operation}: {category}|{operation}：{category}|{operation}：{category}|{operation}：{category}
Unknown|未知|未知|不明
No Armature|无骨架|無骨架|アーマチュアなし
Use F-Curves on clean rigs and evaluate visual motion for constraints and drivers|普通骨架使用 F 曲线，有约束或驱动器时采样可视求值后的动作|一般骨架使用 F 曲線，有約束或驅動器時取樣求值後的動作|通常のリグでは F カーブを使い、制約やドライバーがある場合は評価後の動きをサンプリングします
Capture final evaluated pose including ARP, Rigify, IK constraints and drivers without modifying the rig|采样包含 ARP、Rigify、IK 约束和驱动器效果的最终姿态，保持绑定不变|取樣包含 ARP、Rigify、IK 約束和驅動器效果的最終姿勢，保持綁定不變|リグを変更せずに、ARP、Rigify、IK 制約、ドライバーを適用した最終ポーズを記録します
Exit NLA Tweak Mode before visual export.|请先退出 NLA 微调模式，再按可视求值结果导出。|請先退出 NLA 微調模式，再執行視覺匯出。|ビジュアルエクスポートの前に NLA 調整モードを終了してください。
Import & Export|导入和导出|匯入和匯出|インポートとエクスポート
Humanoid Mapping|人形骨骼映射|人形骨架對應|Humanoid ボーンマッピング
Import a Unity .anim as an Action on the active armature.|将 Unity .anim 作为动作导入活动骨架。|將 Unity .anim 作為動作匯入作用中骨架。|Unity の .anim をアクティブなアーマチュアのアクションとしてインポートします。
Load a Humanoid mapping from a Unity template or FBX metadata.|从 Unity 模板或 FBX 元数据加载人形骨骼映射。|從 Unity 範本或 FBX 中繼資料載入人形骨架對應。|Unity テンプレートまたは FBX メタデータから Humanoid マッピングを読み込みます。
Save FBX Metadata (.fbx.meta)|保存 FBX 元数据（.fbx.meta）|儲存 FBX 中繼資料 (.fbx.meta)|FBX メタデータを保存 (.fbx.meta)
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
Unity AnimationClip (.anim)|Unity 动画片段（.anim）|Unity 動畫片段 (.anim)|Unity アニメーションクリップ (.anim)
Unity AnimationClip or Avatar Mapping|Unity 动画片段或 Avatar 映射|Unity 動畫片段或 Avatar 對應|Unity アニメーションクリップまたは Avatar マッピング
Import Unity .anim|导入 Unity .anim|匯入 Unity .anim|Unity .anim をインポート
Export Unity .anim|导出 Unity .anim|匯出 Unity .anim|Unity .anim をエクスポート
Auto-Map Bones|自动映射骨骼|自動對應骨骼|ボーンを自動マッピング
Load Unity Bone Mapping|加载 Unity 骨骼映射|載入 Unity 骨骼對應|Unity ボーンマッピングを読み込む
Import Dropped Unity Files|导入拖放的 Unity 文件|匯入拖放的 Unity 檔案|ドロップした Unity ファイルをインポート
Save Unity Template (.ht)|保存 Unity 模板（.ht）|儲存 Unity 範本 (.ht)|Unity テンプレートを保存 (.ht)
Save Mapping Preset|保存映射预设|儲存對應預設|マッピングプリセットを保存
Load Mapping Preset|加载映射预设|載入對應預設|マッピングプリセットを読み込む
Clear Mapping|清除映射|清除對應|マッピングをクリア
Freeze Snapshot|冻结快照|凍結快照|スナップショットを固定
Clear Snapshot|清除快照|清除快照|スナップショットをクリア
Pick Active Bone|选取活动骨骼|選取作用中骨骼|アクティブボーンを割り当てる
Select Mapped Bone|选择已映射骨骼|選取已對應骨骼|マッピング済みボーンを選択
Use Clip FPS|使用片段帧率|使用片段影格率|クリップの FPS を使う
Use the clip's sample rate to map seconds to frames instead of the scene FPS|使用片段采样率将秒转换为帧|使用片段取樣率將秒轉換為影格|シーン FPS の代わりにクリップのサンプルレートで秒をフレームに変換
Auto|自动|自動|自動
Start Frame|起始帧|起始影格|開始フレーム
Set Scene Frame Range|设置场景帧范围|設定場景影格範圍|シーンのフレーム範囲を設定
Include Extra Transforms|包含额外变换|包含額外變換|追加のトランスフォームを含める
Include Transform Animation|包含变换动画|包含變換動畫|トランスフォームアニメーションを含める
Include BlendShapes|包含混合形状|包含混合形狀|ブレンドシェイプを含める
Include Armature Prefix|包含骨架前缀|包含骨架前綴|アーマチュアの接頭辞を含める
Include Humanoid IK Goals|包含人形 IK 目标|包含人形 IK 目標|ヒューマノイド IK ターゲットを含める
Evaluation|求值|求值|評価
Fill Missing Bones|补齐缺失骨骼|補齊缺少的骨骼|不足するボーンを補完
Also infer bones left unmapped in Unity metadata|同时推断 Unity 元数据中未映射的骨骼|同時推斷 Unity 中繼資料中未對應的骨骼|Unity メタデータで未割り当てのボーンも推定
Use Mirrored Bone|使用镜像骨骼|使用鏡像骨骼|左右対称のボーンを使う
F-Curve Fast Path|F 曲线快速求值|F 曲線快速求值|F カーブで高速評価
Evaluate Action F-Curves directly|直接求值动作的 F 曲线|直接求值動作的 F 曲線|アクションの F カーブを直接評価
Sample Final Pose (Rig / Constraints)|采样最终姿态（绑定 / 约束）|取樣最終姿勢（綁定 / 約束）|最終ポーズをサンプリング（リグ / 制約）
Rest Pose|静置姿势|靜置姿勢|レストポーズ
Use the rig rest pose as Unity T-pose|将骨架静置姿势用作 Unity T 姿势|將骨架靜置姿勢用作 Unity T 姿勢|リグのレストポーズを Unity の T ポーズとして使う
Virtual T-Pose|虚拟 T 姿势|虛擬 T 姿勢|仮想 T ポーズ
Estimate Unity T-pose from the rig rest pose|根据骨架静置姿势估算 Unity T 姿势|根據骨架靜置姿勢估算 Unity T 姿勢|リグのレストポーズから Unity の T ポーズを推定
Manual Snapshot|手动快照|手動快照|手動スナップショット
Use a captured armature-space T-pose|使用捕获的骨架空间 T 姿势|使用擷取的骨架空間 T 姿勢|記録したアーマチュア空間の T ポーズを使う
External Avatar|外部 Avatar|外部 Avatar|外部 Avatar
Use the imported Unity avatar mapping and calibration data|使用导入的 Unity Avatar 映射和校准数据|使用匯入的 Unity Avatar 對應及校正資料|インポートした Unity Avatar マッピングとキャリブレーションデータを使う
Human Bone|人形骨骼|人形骨骼|ヒューマノイドボーン
Rig Bone|骨架骨骼|骨架骨骼|リグのボーン
Mapping State|映射状态|對應狀態|マッピング状態
None|无|無|なし
Calibration|校准|校正|キャリブレーション
Use Snapshot|使用快照|使用快照|スナップショットを使う
Translate DoF|平移自由度|平移自由度|移動の自由度
Export keyed translations on supported Humanoid bones|导出受支持的人形骨骼平移关键帧|匯出受支援的人形骨骼平移關鍵影格|対応するヒューマノイドボーンの移動キーを出力
Auto T-Pose|自动 T 姿势|自動 T 姿勢|自動 T ポーズ
Calibrate the rig's rest pose to Unity's neutral T-pose|将骨架静置姿势校准到 Unity 中立 T 姿势|將骨架靜置姿勢校正至 Unity 中立 T 姿勢|リグのレストポーズを Unity の基準 T ポーズに合わせる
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
Mapping|映射|對應|マッピング
Select an armature|选择一个骨架|選取一個骨架|アーマチュアを選択
Import|导入|匯入|インポート
Export|导出|匯出|エクスポート
Auto-Map|自动映射|自動對應|自動マッピング
Load Avatar|加载 Avatar|載入 Avatar|Avatar を読み込む
Clear|清除|清除|クリア
Initialize|初始化|初始化|初期化
Save JSON|保存 JSON|儲存 JSON|JSON を保存
Load JSON|加载 JSON|載入 JSON|JSON を読み込む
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
{human} ({bone}) must descend from {ancestor} ({parent})|{human}（{bone}）必须是 {ancestor}（{parent}）的后代|{human}（{bone}）必須是 {ancestor}（{parent}）的後代|{human}（{bone}）は {ancestor}（{parent}）の子孫ボーンである必要があります
Select Unity .anim files and a finite start frame|选择 Unity .anim 文件并设置有限的起始帧|選取 Unity .anim 檔案並設定有限的起始影格|Unity .anim ファイルと有限の開始フレームを指定してください
{name}: Unsupported sections skipped: {sections}|{name}：已跳过不支持的段落：{sections}|{name}：已略過不支援的區段：{sections}|{name}：未対応のセクションをスキップ：{sections}
{name}: {error}|{name}：{error}|{name}：{error}|{name}：{error}
Imported {imported}, failed {failed}|已导入 {imported} 个，失败 {failed} 个|已匯入 {imported} 個，失敗 {failed} 個|インポート {imported} 件、失敗 {failed} 件
Select a Unity .anim file to import|选择要导入的 Unity .anim 文件|選取要匯入的 Unity .anim 檔案|インポートする Unity .anim ファイルを選択してください
Select an armature to export|选择要导出的骨架|選取要匯出的骨架|出力するアーマチュアを選択してください
Assign an Action to the armature|为骨架指定动作|為骨架指定動作|アーマチュアにアクションを割り当ててください
Select an armature and a Unity .anim export path|选择骨架及 Unity .anim 导出路径|選取骨架及 Unity .anim 匯出路徑|アーマチュアと Unity .anim の出力先を指定してください
Mapped {count} Humanoid bones|已映射 {count} 根人形骨骼|已對應 {count} 根人形骨骼|ヒューマノイドボーンを {count} 本割り当てました
Select a mapping file|选择映射文件|選取對應檔案|マッピングファイルを選択してください
Mapped {count} bones|已映射 {count} 根骨骼|已對應 {count} 根骨骼|ボーンを {count} 本割り当てました
{count} unmatched: {bindings}|{count} 项未匹配：{bindings}|{count} 項未配對：{bindings}|未一致 {count} 件：{bindings}
{count} missing required: {bindings}|缺少 {count} 项必需的绑定：{bindings}|缺少 {count} 項必需的繫結：{bindings}|必須の割り当てが {count} 件不足：{bindings}
{count} hierarchy issues: {issues}|{count} 项层级问题：{issues}|{count} 項階層問題：{issues}|階層の問題 {count} 件：{issues}
No Humanoid bindings in the metadata match the active armature|元数据中的人形绑定均与活动骨架不匹配|中繼資料中的人形繫結均與作用中骨架不相符|メタデータにアクティブなアーマチュアと一致する割り当てがありません
Suspicious Humanoid bindings ({bindings})|可疑的人形绑定（{bindings}）|可疑的人形繫結（{bindings}）|確認が必要なヒューマノイド割り当て（{bindings}）
Drop Unity .anim, .ht or .meta files|拖放 Unity .anim、.ht 或 .meta 文件|拖放 Unity .anim、.ht 或 .meta 檔案|Unity の .anim、.ht、.meta ファイルをドロップしてください
Captured {count} bones|已捕获 {count} 根骨骼|已擷取 {count} 根骨骼|ボーンを {count} 本記録しました
Choose a Unity Humanoid slot|选择一个 Unity 人形槽位|選取一個 Unity 人形插槽|Unity ヒューマノイドスロットを選択してください
Select an active rig bone first|请先选中活动骨架骨骼|請先選取作用中的骨架骨骼|先にリグのアクティブボーンを選択してください
The active bone has no mirrored counterpart|活动骨骼没有对应的镜像骨骼|作用中骨骼沒有對應的鏡像骨骼|アクティブボーンに対応する対称ボーンがありません
Enter Pose or Edit Mode to select a mapped bone|进入姿势模式或编辑模式以选择已映射骨骼|進入姿勢模式或編輯模式以選取已對應骨骼|ポーズモードまたは編集モードで割り当て済みボーンを選択してください
This slot has no existing rig bone|该槽位没有对应的现有骨骼|此插槽沒有對應的現有骨骼|このスロットに既存のリグボーンが割り当てられていません
No AnimationClip mapping found in Unity YAML|Unity YAML 中未找到 AnimationClip 映射|Unity YAML 中找不到 AnimationClip 對應|Unity YAML に AnimationClip マッピングが見つかりません
Only Legacy and Generic clips are supported|仅支持 Legacy 和 Generic 片段|僅支援 Legacy 與 Generic 片段|Legacy と Generic のクリップに対応しています
The animation frame rate must be positive and finite|动画帧率必须为有限正数|動畫影格率必須為有限正數|アニメーションの FPS には有限の正の値が必要です
Unknown export evaluation mode {mode!r}|未知的导出求值模式 {mode!r}|未知的匯出求值模式 {mode!r}|不明な出力評価モード {mode!r}
Humanoid sync requires Hips mapped to an existing rig bone|人形同步要求将髋部映射到现有骨骼|人形同步要求將髖部對應至現有骨骼|ヒューマノイド同期には Hips の割り当てが必要です
Expected a Humanoid clip|需要人形片段|需要人形片段|ヒューマノイドクリップが必要です
Expected an armature object|需要骨架物体|需要骨架物件|アーマチュアオブジェクトが必要です
Expected a JSON preset with a bone_map of human names to rig bone names|需要包含人形名称到骨架骨骼名称映射 bone_map 的 JSON 预设|需要包含人形名稱至骨架骨骼名稱對應 bone_map 的 JSON 預設|ヒューマノイド名とリグのボーン名を結ぶ bone_map を含む JSON プリセットが必要です
Export the active armature's Action as a Unity .anim.|将活动骨架的动作导出为 Unity .anim。|將作用中骨架的動作匯出為 Unity .anim。|アクティブなアーマチュアのアクションを Unity .anim に出力します。
Map Humanoid bones by name and hierarchy.|按名称和层级映射人形骨骼。|依名稱與階層對應人形骨骼。|名前と階層に基づいてヒューマノイドボーンを割り当てます。
Import avatar bindings before importing any clips dropped with them.|先导入 Avatar 绑定，再导入一同拖放的片段。|先匯入 Avatar 繫結，再匯入一同拖放的片段。|同時にドロップしたクリップより先に Avatar の割り当てを読み込みます。
Write the active rig's mapping as a Unity HumanTemplate.|将活动骨架的映射写为 Unity HumanTemplate。|將作用中骨架的對應寫為 Unity HumanTemplate。|アクティブリグのマッピングを Unity HumanTemplate として保存します。
Save the active rig's Humanoid mapping as JSON.|将活动骨架的人形映射保存为 JSON。|將作用中骨架的人形對應儲存為 JSON。|アクティブリグのヒューマノイドマッピングを JSON で保存します。
Load a JSON Humanoid mapping preset into the active rig.|将 JSON 人形映射预设加载到活动骨架。|將 JSON 人形對應預設載入作用中骨架。|JSON のヒューマノイドマッピングプリセットをアクティブリグに読み込みます。
Clear the active armature's bindings, leaving editable rows.|清除活动骨架的绑定并保留可编辑行。|清除作用中骨架的繫結並保留可編輯列。|アクティブなアーマチュアの割り当てを解除し、編集用の行を残します。
Use the currently evaluated pose as the virtual T-pose.|将当前求值后的姿势用作虚拟 T 姿势。|將目前求值後的姿勢用作虛擬 T 姿勢。|現在の評価済みポーズを仮想 T ポーズとして使います。
Discard the saved T-pose and resume normal calibration.|丢弃已保存的 T 姿势并恢复常规校准。|捨棄已儲存的 T 姿勢並恢復一般校正。|保存した T ポーズを破棄し、通常のキャリブレーションに戻します。
Bind the active bone, or its opposite-side counterpart with Shift.|绑定活动骨骼，按住 Shift 则绑定另一侧的对应骨骼。|繫結作用中骨骼，按住 Shift 則繫結另一側的對應骨骼。|アクティブボーンを割り当てます。Shift を押すと反対側のボーンを割り当てます。
Reveal and select the mapped bone in Pose or Edit Mode.|在姿势或编辑模式下显示并选中已映射的骨骼。|在姿勢或編輯模式中顯示並選取已對應的骨骼。|ポーズモードまたは編集モードで割り当て済みボーンを表示して選択します。
{name}: UpperChest is unmapped; omitting UpperChestTDOF channels|{name}：未映射上胸部，已省略 UpperChestTDOF 通道|{name}：未對應上胸部，已省略 UpperChestTDOF 通道|{name}：上胸の割り当てがないため UpperChestTDOF チャンネルを省略します
Type pending import|导入后确定类型|匯入後確定類型|インポート時にタイプが確定
{count} clips selected|已选择 {count} 个片段|已選取 {count} 個片段|{count} 件のクリップを選択中
{name} · {kind}|{name} · {kind}|{name} · {kind}|{name} · {kind}
 · {rate:g} FPS| · {rate:g} FPS| · {rate:g} FPS| · {rate:g} FPS
AnimationClip preview unavailable|无法预览 AnimationClip|無法預覽 AnimationClip|AnimationClip をプレビューできません
filepath|文件路径|檔案路徑|ファイルパス
directory|目录|目錄|ディレクトリ
human_bone|人形骨骼|人形骨骼|ヒューマノイドボーン
No previous .anim path is saved on this Action|此动作未保存上次使用的 .anim 路径|此動作未儲存上次使用的 .anim 路徑|このアクションには前回の .anim パスが保存されていません
No T-pose snapshot is captured on this armature|此骨架尚未捕获 T 姿势快照|此骨架尚未擷取 T 姿勢快照|このアーマチュアには T ポーズのスナップショットがありません
Action: {name} · {frames}|动作：{name} · {frames}|動作：{name} · {frames}|アクション：{name} · {frames}
Advanced|高级|進階|詳細設定
Armature|骨架|骨架|アーマチュア
Armature has no Humanoid mapping|骨架没有有效的人形映射|骨架沒有有效的人形對應|アーマチュアに有効な Humanoid 割り当てがありません
Auto → {type}|自动 → {type}|自動 → {type}|自動 → {type}
BlendShapes|混合形状|混合形狀|ブレンドシェイプ
Bone Region|骨骼区域|骨骼區域|ボーンの部位
Bones|骨骼|骨骼|ボーン
Body|身体|身體|体
Hands|手部|手部|手
Face|面部|臉部|顔
Off|关闭|關閉|オフ
2D Map|2D 骨骼图|2D 骨骼圖|2D ボーンマップ
2D Map Tab|2D 骨骼图选项卡|2D 骨骼圖頁籤|2D ボーンマップのタブ
DotAnim: Toggle 2D Humanoid Map|DotAnim：切换 2D 人形骨骼图|DotAnim：切換 2D 人形骨骼圖|DotAnim: 2D ヒューマノイドマップの表示切替
DotAnim: 2D Humanoid Map Tab|DotAnim：2D 人形骨骼图选项卡|DotAnim：2D 人形骨骼圖頁籤|DotAnim: 2D ヒューマノイドマップのタブ
Show or hide the current rig's 2D Humanoid map.|显示或隐藏当前骨架的 2D 人形骨骼图。|顯示或隱藏目前骨架的 2D 人形骨骼圖。|現在のリグの 2D ヒューマノイドマップを表示または非表示にします。
Switch the 2D Humanoid map tab or hide the map.|切换 2D 人形骨骼图选项卡，或隐藏骨骼图。|切換 2D 人形骨骼圖頁籤，或隱藏骨骼圖。|2D ヒューマノイドマップのタブを切り替えるか、マップを非表示にします。
Pick Humanoid Joint|拾取人形骨骼关节|選取人形骨骼關節|ヒューマノイドの関節を選択
Select or bind a joint in the 2D Humanoid map.|在 2D 人形骨骼图中选择或绑定关节。|在 2D 人形骨骼圖中選取或綁定關節。|2D ヒューマノイドマップで関節を選択または割り当てます。
Dock Corner|停靠角落|停駐角落|表示位置
Bottom Left|左下|左下|左下
Bottom Right|右下|右下|右下
Top Left|左上|左上|左上
Top Right|右上|右上|右上
Map Scale|骨骼图缩放|骨骼圖縮放|マップの拡大率
Map Opacity|骨骼图不透明度|骨骼圖不透明度|マップの不透明度
Show Binding Label|显示绑定标签|顯示綁定標籤|割り当てラベルを表示
Unmapped|未映射|未對應|未割り当て
×|×|×|×
{req}/{req_total} Req · {mapped}/{total}|必需 {req}/{req_total} · {mapped}/{total}|必需 {req}/{req_total} · {mapped}/{total}|必須 {req}/{req_total} · {mapped}/{total}
Click: Select{sep}Shift/Ctrl: Multi{sep}Alt: Mirror{sep}Right-Click: Bind Active Bone|单击：选择{sep}Shift/Ctrl：多选{sep}Alt：镜像选择{sep}右键：绑定活动骨骼|點擊：選取{sep}Shift/Ctrl：多選{sep}Alt：鏡像選取{sep}右鍵：綁定作用中骨骼|クリック：選択{sep}Shift/Ctrl：複数選択{sep}Alt：ミラー選択{sep}右クリック：アクティブボーンを割り当て
Required|必需|必要|必須
Choose a finite event frame|请选择有限的事件帧|請選擇有限的事件影格|有限のイベントフレームを指定してください
Choose an existing Action|请选择现有动作|請選擇現有動作|既存のアクションを選択してください
Choose an existing export folder|请选择现有导出文件夹|請選擇現有匯出資料夾|既存のエクスポート先フォルダーを選択してください
Clear Invalid|清除无效映射|清除無效對應|無効な割り当てを解除
Cleared {count} invalid bindings|已清除 {count} 个无效映射|已清除 {count} 個無效對應|無効な割り当てを {count} 件解除しました
Click to bind the active bone. Shift+Click to bind its mirrored bone.|单击绑定活动骨骼，Shift+单击绑定镜像骨骼。|點擊綁定作用中骨骼，Shift+點擊綁定鏡像骨骼。|クリックでアクティブボーンを、Shift+クリックで反対側のボーンを割り当てます。
Clip Content|片段内容|剪輯內容|クリップの内容
Clip Filter|片段筛选|剪輯篩選|クリップフィルター
Content|内容|內容|内容
Could not enter Object Mode|无法进入物体模式|無法進入物件模式|オブジェクトモードに切り替えられませんでした
Could not enter Pose Mode|无法进入姿势模式|無法進入姿勢模式|ポーズモードに切り替えられませんでした
Could not open the clip folder|无法打开片段文件夹|無法開啟剪輯資料夾|クリップのフォルダーを開けませんでした
Delete Clip|删除片段|刪除剪輯|クリップを削除
Delete from all objects|从所有物体删除|從所有物件刪除|すべてのオブジェクトから削除
Remove the Action {name} from this rig?|要从此骨架移除动作 {name} 吗？|要從此骨架移除動作 {name} 嗎？|このリグからアクション {name} を解除しますか？
Action also used by {names}|动作也由 {names} 使用|動作也由 {names} 使用|このアクションは {names} でも使用されています
Delete the Action {name}?|要删除动作 {name} 吗？|要刪除動作 {name} 嗎？|アクション {name} を削除しますか？
Direction|方向|方向|方向
Left to Right|从左到右|從左到右|左から右
Right to Left|从右到左|從右到左|右から左
DotAnim: Auto-Map Bones|DotAnim：自动映射骨骼|DotAnim：自動對應骨骼|DotAnim: ボーンを自動割り当て
DotAnim: Clear Invalid Bindings|DotAnim：清除无效映射|DotAnim：清除無效對應|DotAnim: 無効な割り当てを解除
DotAnim: Clear Mapping|DotAnim：清除映射|DotAnim：清除對應|DotAnim: 割り当てを解除
DotAnim: Clear Slot|DotAnim：清除槽位|DotAnim：清除欄位|DotAnim: スロットをクリア
DotAnim: Clear Snapshot|DotAnim：清除快照|DotAnim：清除快照|DotAnim: スナップショットを消去
DotAnim: Copy Diagnostic Info|DotAnim：复制诊断信息|DotAnim：複製診斷資訊|DotAnim: 診断情報をコピー
DotAnim: Copy Name|DotAnim：复制名称|DotAnim：複製名稱|DotAnim: 名前をコピー
DotAnim: Delete Clip|DotAnim：删除片段|DotAnim：刪除剪輯|DotAnim: クリップを削除
DotAnim: Delete Mapping Preset|DotAnim：删除映射预设|DotAnim：刪除對應預設|DotAnim: 割り当てプリセットを削除
DotAnim: Dismiss Notice|DotAnim：关闭通知|DotAnim：關閉通知|DotAnim: 通知を閉じる
DotAnim: Export All to Folder|DotAnim：全部导出到文件夹|DotAnim：全部匯出到資料夾|DotAnim: すべてフォルダーにエクスポート
DotAnim: Export Unity .anim|DotAnim：导出 Unity .anim|DotAnim：匯出 Unity .anim|DotAnim: Unity .anim をエクスポート
DotAnim: Focus Animated Bone|DotAnim：定位动画骨骼|DotAnim：定位動畫骨骼|DotAnim: アニメーション付きボーンを選択
DotAnim: Focus ShapeKey|DotAnim：定位形态键|DotAnim：定位形態鍵|DotAnim: シェイプキーを選択
DotAnim: Freeze Snapshot|DotAnim：捕获快照|DotAnim：擷取快照|DotAnim: スナップショットを記録
DotAnim: Import Dropped Unity Files|DotAnim：导入拖放的 Unity 文件|DotAnim：匯入拖放的 Unity 檔案|DotAnim: ドロップした Unity ファイルをインポート
DotAnim: Import Unity .anim|DotAnim：导入 Unity .anim|DotAnim：匯入 Unity .anim|DotAnim: Unity .anim をインポート
DotAnim: Jump to Event Frame|DotAnim：跳转到事件帧|DotAnim：跳至事件影格|DotAnim: イベントフレームに移動
DotAnim: Load Mapping Preset|DotAnim：加载映射预设|DotAnim：載入對應預設|DotAnim: 割り当てプリセットを読み込む
DotAnim: Load Unity Bone Mapping|DotAnim：加载 Unity 骨骼映射|DotAnim：載入 Unity 骨骼對應|DotAnim: Unity ボーン割り当てを読み込む
DotAnim: Mirror Mapping|DotAnim：镜像映射|DotAnim：鏡像對應|DotAnim: 割り当てを左右反転
DotAnim: Mute ShapeKey Animation|DotAnim：静音形态键动画|DotAnim：靜音形態鍵動畫|DotAnim: シェイプキーアニメーションをミュート
DotAnim: Open Clip Folder|DotAnim：打开片段文件夹|DotAnim：開啟剪輯資料夾|DotAnim: クリップのフォルダーを開く
DotAnim: Pick Active Bone|DotAnim：拾取活动骨骼|DotAnim：拾取作用中骨骼|DotAnim: アクティブボーンを割り当て
DotAnim: Preview Snapshot|DotAnim：预览快照|DotAnim：預覽快照|DotAnim: スナップショットをプレビュー
DotAnim: Quick Re-Export|DotAnim：快速重新导出|DotAnim：快速重新匯出|DotAnim: クイック再エクスポート
DotAnim: Reset Neutral Pose|DotAnim：重置中立姿势|DotAnim：重設中立姿勢|DotAnim: ニュートラルポーズに戻す
DotAnim: Save FBX Metadata (.fbx.meta)|DotAnim：保存 FBX 元数据（.fbx.meta）|DotAnim：儲存 FBX 中繼資料 (.fbx.meta)|DotAnim: FBX メタデータ (.fbx.meta) を保存
DotAnim: Save Mapping Preset|DotAnim：保存映射预设|DotAnim：儲存對應預設|DotAnim: 割り当てプリセットを保存
DotAnim: Save Unity Template (.ht)|DotAnim：保存 Unity 模板（.ht）|DotAnim：儲存 Unity 範本 (.ht)|DotAnim: Unity テンプレート (.ht) を保存
DotAnim: Select Mapped Bone|DotAnim：选择已映射骨骼|DotAnim：選取已對應骨骼|DotAnim: 割り当て済みボーンを選択
DotAnim: Select Scene Armature|DotAnim：选择场景骨架|DotAnim：選取場景骨架|DotAnim: シーンのアーマチュアを選択
DotAnim: Switch Clip|DotAnim：切换片段|DotAnim：切換剪輯|DotAnim: クリップを切り替え
DotAnim: Sync Scene Range|DotAnim：同步场景帧范围|DotAnim：同步場景影格範圍|DotAnim: シーンのフレーム範囲を同期
DotAnim: Toggle Fake User|DotAnim：切换伪用户|DotAnim：切換假使用者|DotAnim: フェイクユーザーを切り替え
Duration|时长|長度|長さ
Events|事件|事件|イベント
Events ({count})|事件（{count}）|事件（{count}）|イベント ({count})
Export All…|全部导出…|全部匯出…|すべてエクスポート…
Export Visually|按可视求值结果导出|依視覺結果匯出|評価後の動きでエクスポート
Exported {exported}, failed {failed}|已导出 {exported} 个，失败 {failed} 个|已匯出 {exported} 個，失敗 {failed} 個|エクスポート {exported} 件、失敗 {failed} 件
External Avatar loaded|已加载外部 Avatar|已載入外部 Avatar|外部アバター読み込み済み
Fit the scene range to the imported clip, for example frames 1–61|将场景帧范围设为导入片段的范围，例如第 1–61 帧|將場景影格範圍設為匯入剪輯的範圍，例如第 1–61 格|シーンの範囲をインポートしたクリップに合わせます。例：1～61 フレーム
Follow Clip Metadata|跟随片段元数据|依剪輯中繼資料|クリップのメタデータに従う
FPS|帧率|影格速率|FPS
Frame|帧|影格|フレーム
Frames|帧范围|影格範圍|フレーム範囲
Imported (.anim)|已导入（.anim）|已匯入 (.anim)|インポート済み (.anim)
Imported '{name}'|已导入“{name}”|已匯入「{name}」|「{name}」をインポートしました
Imported '{name}' ({content})|已导入“{name}”（{content}）|已匯入「{name}」（{content}）|「{name}」をインポートしました（{content}）
Include Humanoid hand and foot IK tracks, for example LeftFootT|包含人形手脚 IK 轨道，例如 LeftFootT|包含 Humanoid 手腳 IK 軌道，例如 LeftFootT|Humanoid の手足の IK トラックを含めます。例：LeftFootT
Include facial curves, for example blendShape.Blink|包含面部曲线，例如 blendShape.Blink|包含臉部曲線，例如 blendShape.Blink|表情カーブを含めます。例：blendShape.Blink
Export Bone Translation|导出骨骼平移|匯出骨骼平移|ボーンの移動をエクスポート
Export bone shifts for Chest, UpperChest, Neck, Shoulders and UpperLegs (requires Translate DoF enabled on Unity Avatar)|导出胸部、上胸部、颈部、肩部和大腿的位移（需在 Unity Avatar 上启用 Translate DoF）|匯出胸部、上胸部、頸部、肩部與大腿的位移（需在 Unity Avatar 上啟用 Translate DoF）|胸、上胸、首、肩、太ももの移動をエクスポートします（Unity の Avatar で Translate DoF を有効にしてください）
Include transform curves, for example a keyed accessory bone|包含变换曲线，例如带关键帧的配饰骨骼|包含變換曲線，例如有關鍵影格的配件骨骼|トランスフォームカーブを含めます。例：キー付きのアクセサリーボーン
Invalid {count}|无效 {count} 个|無效 {count} 個|無効 {count} 件
Keep Action in File|在文件中保留动作|在檔案中保留動作|アクションをファイルに保持
Enable Blender Fake User to keep the Action in the file when unused|启用 Blender 伪用户，保留未使用的动作|啟用 Blender 假使用者，保留未使用的動作|Blender のフェイクユーザーを有効にして未使用のアクションをファイルに保持します
Keep the Action in the blend file even if no object uses it|即使没有物体使用，也在 .blend 文件中保留该动作|即使沒有物件使用，也在 .blend 檔案中保留該動作|オブジェクトから参照されていなくても .blend ファイルにアクションを保存します
Last Notice|最近通知|最近通知|最新の通知
Loop|循环|循環|ループ
Loop Time|循环时间|循環時間|ループタイム
Loop On|循环开启|開啟循環|ループを有効化
Loop Off|循环关闭|關閉循環|ループを無効化
Reuse the imported Loop Time value|使用导入片段的循环时间设置|使用匯入剪輯的循環時間設定|インポートしたクリップのループタイム設定を使用します
Enable Loop Time, for example for a walk cycle|启用循环时间，例如用于行走循环|啟用循環時間，例如用於行走循環|ループタイムを有効にします。例：歩行サイクル
Disable Loop Time, for example for a jump|关闭循环时间，例如用于单次跳跃|關閉循環時間，例如用於單次跳躍|ループタイムを無効にします。例：単発のジャンプ
Mapped {mapped}/{total} · Required {required}/{required_total}|已映射 {mapped}/{total} · 必需 {required}/{required_total}|已對應 {mapped}/{total} · 必要 {required}/{required_total}|割り当て済み {mapped}/{total} · 必須 {required}/{required_total}
Mapping Presets|映射预设|對應預設|割り当てプリセット
Mirror L→R|镜像 左→右|鏡像 左→右|ミラー 左→右
Mirror R→L|镜像 右→左|鏡像 右→左|ミラー 右→左
Mirrored {count} bindings|已镜像 {count} 个绑定|已鏡像 {count} 個綁定|{count} 件の割り当てを反対側にコピーしました
Mute|静音|靜音|ミュート
Name copied to the clipboard|名称已复制到剪贴板|名稱已複製到剪貼簿|名前をクリップボードにコピーしました
Neutral|中立姿势|中立姿勢|ニュートラル
New Rig Defaults|新骨架默认设置|新骨架預設設定|新規リグの初期設定
No Action|无动作|無動作|アクションなし
No BlendShapes|无混合形状|無混合形狀|ブレンドシェイプなし
No IK Goals|无 IK 目标|無 IK 目標|IK ゴールなし
No Prefix|无前缀|無前綴|接頭辞なし
No Transforms|无变换|無變換|トランスフォームなし
No mapping presets saved|没有已保存的映射预设|沒有已儲存的對應預設|保存された割り当てプリセットはありません
Not captured|未捕获|未擷取|未記録
Not loaded|未加载|未載入|未読み込み
ON: "Armature/Hips/Spine" · OFF: "Hips/Spine"|开启："Armature/Hips/Spine" · 关闭："Hips/Spine"|開啟："Armature/Hips/Spine" · 關閉："Hips/Spine"|オン："Armature/Hips/Spine" · オフ："Hips/Spine"
ON: 1 second at 60 FPS spans 60 frames · OFF: use the scene FPS|开启：60 FPS 下 1 秒为 60 帧 · 关闭：使用场景帧率|開啟：60 FPS 下 1 秒為 60 格 · 關閉：使用場景影格速率|オン：60 FPS の 1 秒は 60 フレーム · オフ：シーンの FPS を使用
Presets|预设|預設|プリセット
Preview Snapshot|预览快照|預覽快照|スナップショットをプレビュー
Previewing {count} snapshot bones|正在预览快照中的 {count} 根骨骼|正在預覽快照中的 {count} 個骨骼|スナップショットの {count} ボーンをプレビューしました
Write changes back to the linked .anim file (previous file is backed up outside Assets)|将更改写回关联的 .anim 文件（上一版备份在 Assets 之外）|將變更寫回連結的 .anim 檔案（上一版備份在 Assets 以外）|変更をリンク先の .anim ファイルに書き戻します（前のファイルは Assets の外にバックアップします）
Synced {name} ({keys} keys, previous version backed up) — switch back to Unity to auto-reload|已同步 {name}（{keys} 个关键帧，上一版已备份），切换回 Unity 即可自动重新加载|已同步 {name}（{keys} 個關鍵影格，上一版已備份），切換回 Unity 即可自動重新載入|{name} を同期しました（キー {keys} 個、前の版をバックアップ済み）。Unity に戻ると自動で再読み込みします
Exported {name} ({keys} keys) — switch back to Unity to auto-reload|已导出 {name}（{keys} 个关键帧），切换回 Unity 即可自动重新加载|已匯出 {name}（{keys} 個關鍵影格），切換回 Unity 即可自動重新載入|{name} をエクスポートしました（キー {keys} 個）。Unity に戻ると自動で再読み込みします
Reveal and select the mapped bone, entering Pose Mode when needed.|显示并选择已映射骨骼，必要时进入姿势模式。|顯示並選取已對應骨骼，必要時進入姿勢模式。|割り当て済みボーンを表示して選択します。必要に応じてポーズモードに切り替えます。
Rig bone {name} does not exist|骨架中不存在骨骼 {name}|骨架中不存在骨骼 {name}|リグボーン {name} がありません
Rig bone {name} is bound to multiple slots|骨骼 {name} 已绑定到多个槽位|骨骼 {name} 已綁定到多個欄位|リグボーン {name} が複数のスロットに割り当てられています
Rig: {name} · {type}|骨架：{name} · {type}|骨架：{name} · {type}|リグ：{name} · {type}
Root|根节点|根節點|ルート
Search BlendShapes|搜索混合形状|搜尋混合形狀|ブレンドシェイプを検索
Search Bones|搜索骨骼|搜尋骨骼|ボーンを検索
Select '{name}'|选择“{name}”|選取「{name}」|「{name}」を選択
Skipped|含已跳过内容|含已略過內容|一部スキップ
Snapshot: {count} bones|快照：{count} 根骨骼|快照：{count} 個骨骼|スナップショット：{count} ボーン
Sync Scene Range|同步场景帧范围|同步場景影格範圍|シーンのフレーム範囲を同期
The Action has no frame range|该动作没有帧范围|此動作沒有影格範圍|アクションにフレーム範囲がありません
The ShapeKey no longer exists|形态键已不存在|形態鍵已不存在|シェイプキーが見つかりません
The clip folder is unavailable|片段文件夹不可用|剪輯資料夾無法使用|クリップのフォルダーにアクセスできません
The mesh has no ShapeKeys in this view layer|当前视图层中的网格没有形态键|目前視圖層中的網格沒有形態鍵|このビューレイヤーのメッシュにシェイプキーがありません
The target object is hidden or unavailable in this view layer|目标物体在当前视图层中隐藏或不可用|目標物件在目前視圖層中隱藏或無法使用|対象オブジェクトはこのビューレイヤーで非表示か使用できません
Type|类型|類型|タイプ
Unmatched BlendShapes|未匹配的混合形状|未配對的混合形狀|未対応のブレンドシェイプ
Unmatched transforms: {count}|未匹配的变换：{count}|未配對的變換：{count}|未対応のトランスフォーム：{count}
Updates Humanoid mapping only; preserves GUID and other FBX settings|只更新人形映射，保留 GUID 和其他 FBX 设置|只更新 Humanoid 對應，保留 GUID 和其他 FBX 設定|Humanoid の割り当てのみ更新し、GUID と他の FBX 設定は保持します
f{frame:g} · {name}|第 {frame:g} 帧 · {name}|第 {frame:g} 格 · {name}|{frame:g} フレーム · {name}
{count} bones|{count} 根骨骼|{count} 個骨骼|{count} ボーン
{count} BlendShapes|{count} 个混合形状|{count} 個混合形狀|{count} ブレンドシェイプ
{count} events|{count} 个事件|{count} 個事件|{count} イベント
{duration:g} s|{duration:g} 秒|{duration:g} 秒|{duration:g} 秒
{minimum:g}% → {maximum:g}%|{minimum:g}% → {maximum:g}%|{minimum:g}% → {maximum:g}%|{minimum:g}% → {maximum:g}%
{rate:g} FPS|{rate:g} FPS|{rate:g} FPS|{rate:g} FPS
{start:g}–{end:g}f|第 {start:g}–{end:g} 帧|第 {start:g}–{end:g} 格|{start:g}～{end:g} フレーム
"""


# Mapping labels use Unity's canonical bone names as message IDs.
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
    'Foot': ('脚', '足部', '足'),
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

_FINGER_SEGMENTS = (
    ('Proximal', ('近节', '近節', '基節')),
    ('Intermediate', ('中节', '中節', '中節')),
    ('Distal', ('远节', '遠節', '末節')),
)
_SIDES = (('Left', ('左', '左', '左')), ('Right', ('右', '右', '右')))


def _combine(*terms: tuple[str, ...], separator: str = '') -> tuple[str, ...]:
    return tuple(separator.join(words) for words in zip(*terms, strict=True))


def _bone_rows() -> dict[str, tuple[str, ...]]:
    entries = dict(_BONES)
    for side, prefix in _SIDES:
        for name, labels in _LIMBS.items():
            entries[side + name.replace(' ', '')] = _combine(prefix, labels)
        for finger, labels in _FINGERS.items():
            for segment, joint in _FINGER_SEGMENTS:
                entries[f'{side}{finger}{segment}'] = _combine(prefix, labels, joint)
    return entries


def _build_translations(
    labels: dict[str, tuple[str, ...]], rows: str,
) -> dict[str, dict[tuple[str, str], str]]:
    entries = dict(labels)
    for line in rows.splitlines():
        msgid, simplified, traditional, japanese = line.split('|')
        if msgid in entries:
            raise ValueError(f'Duplicate translation message: {msgid}')
        entries[msgid] = (simplified, traditional, japanese)
    catalog = {
        locale: {('*', msgid): text[index] for msgid, text in entries.items()}
        for index, locale in enumerate(('zh_HANS', 'zh_HANT', 'ja_JP'))
    }
    catalog.update({alias: catalog[locale] for alias, locale in _ALIASES.items()})
    catalog['en_US'] = {('*', msgid): msgid for msgid in entries}
    return catalog


TRANSLATIONS = _build_translations(_bone_rows(), _ROWS)


def build_translations_dict(
    context: str = '*', *, catalog: TranslationCatalog = TRANSLATIONS,
) -> dict[str, dict[tuple[str, str], str]]:
    """Copy localized messages into the requested registration context."""
    return {
        locale: {(context, msgid): text for (_, msgid), text in messages.items()}
        for locale, messages in catalog.items() if locale != 'en_US'
    }


def lookup_translation(
    locale: str, msgid: str, context: str = '*', *, catalog: TranslationCatalog = TRANSLATIONS,
) -> str:
    """Return a translated message ID, falling back to the original English text."""
    messages = catalog.get(locale, {})
    return messages.get((context, msgid), messages.get(('*', msgid), msgid))

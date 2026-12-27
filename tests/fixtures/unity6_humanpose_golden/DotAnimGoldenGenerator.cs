// SPDX-License-Identifier: MIT OR GPL-3.0-or-later
// Reproducible Unity Editor script to sample synthetic HumanPoseHandler ground-truth poses.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEngine;

public static class DotAnimGoldenGenerator
{
    private struct BoneSpec
    {
        public string Name;
        public string Parent;
        public string HumanName; // empty if non-human root
        public Vector3 WorldPos;
    }

    private static List<BoneSpec> BuildFull55Specs()
    {
        // Standard Unity left-handed Y-up T-pose facing +Z, arms along -X (left) and +X (right).
        var list = new List<BoneSpec>
        {
            new BoneSpec { Name = "Hips", Parent = "", HumanName = "Hips", WorldPos = new Vector3(0f, 1.00f, 0f) },
            new BoneSpec { Name = "Spine", Parent = "Hips", HumanName = "Spine", WorldPos = new Vector3(0f, 1.12f, 0f) },
            new BoneSpec { Name = "Chest", Parent = "Spine", HumanName = "Chest", WorldPos = new Vector3(0f, 1.26f, 0f) },
            new BoneSpec { Name = "UpperChest", Parent = "Chest", HumanName = "UpperChest", WorldPos = new Vector3(0f, 1.40f, 0f) },
            new BoneSpec { Name = "Neck", Parent = "UpperChest", HumanName = "Neck", WorldPos = new Vector3(0f, 1.52f, 0f) },
            new BoneSpec { Name = "Head", Parent = "Neck", HumanName = "Head", WorldPos = new Vector3(0f, 1.60f, 0f) },
            new BoneSpec { Name = "Jaw", Parent = "Head", HumanName = "Jaw", WorldPos = new Vector3(0f, 1.62f, 0.06f) },
            new BoneSpec { Name = "LeftEye", Parent = "Head", HumanName = "LeftEye", WorldPos = new Vector3(-0.035f, 1.68f, 0.08f) },
            new BoneSpec { Name = "RightEye", Parent = "Head", HumanName = "RightEye", WorldPos = new Vector3(0.035f, 1.68f, 0.08f) },
        };

        // Legs (Left = -X, Right = +X)
        foreach (int side in new[] { -1, 1 })
        {
            string lr = side < 0 ? "Left" : "Right";
            float sx = side * 0.10f;
            list.Add(new BoneSpec { Name = lr + "UpperLeg", Parent = "Hips", HumanName = lr + "UpperLeg", WorldPos = new Vector3(sx, 0.96f, 0f) });
            list.Add(new BoneSpec { Name = lr + "LowerLeg", Parent = lr + "UpperLeg", HumanName = lr + "LowerLeg", WorldPos = new Vector3(sx, 0.52f, 0f) });
            list.Add(new BoneSpec { Name = lr + "Foot", Parent = lr + "LowerLeg", HumanName = lr + "Foot", WorldPos = new Vector3(sx, 0.10f, 0f) });
            list.Add(new BoneSpec { Name = lr + "Toes", Parent = lr + "Foot", HumanName = lr + "Toes", WorldPos = new Vector3(sx, 0.02f, 0.12f) });
        }

        // Arms & Fingers (Left = -X, Right = +X)
        foreach (int side in new[] { -1, 1 })
        {
            string lr = side < 0 ? "Left" : "Right";
            list.Add(new BoneSpec { Name = lr + "Shoulder", Parent = "UpperChest", HumanName = lr + "Shoulder", WorldPos = new Vector3(side * 0.08f, 1.45f, 0f) });
            list.Add(new BoneSpec { Name = lr + "UpperArm", Parent = lr + "Shoulder", HumanName = lr + "UpperArm", WorldPos = new Vector3(side * 0.18f, 1.45f, 0f) });
            list.Add(new BoneSpec { Name = lr + "LowerArm", Parent = lr + "UpperArm", HumanName = lr + "LowerArm", WorldPos = new Vector3(side * 0.46f, 1.45f, 0f) });
            list.Add(new BoneSpec { Name = lr + "Hand", Parent = lr + "LowerArm", HumanName = lr + "Hand", WorldPos = new Vector3(side * 0.72f, 1.45f, 0f) });

            // Thumb (slightly forward +Z)
            list.Add(new BoneSpec { Name = lr + "ThumbProximal", Parent = lr + "Hand", HumanName = lr + " Thumb Proximal", WorldPos = new Vector3(side * 0.75f, 1.44f, 0.03f) });
            list.Add(new BoneSpec { Name = lr + "ThumbIntermediate", Parent = lr + "ThumbProximal", HumanName = lr + " Thumb Intermediate", WorldPos = new Vector3(side * 0.78f, 1.44f, 0.055f) });
            list.Add(new BoneSpec { Name = lr + "ThumbDistal", Parent = lr + "ThumbIntermediate", HumanName = lr + " Thumb Distal", WorldPos = new Vector3(side * 0.805f, 1.44f, 0.075f) });

            string[] fingers = { "Index", "Middle", "Ring", "Little" };
            float[] zOffsets = { 0.03f, 0.01f, -0.01f, -0.03f };
            for (int f = 0; f < fingers.Length; f++)
            {
                string fn = fingers[f];
                float z = zOffsets[f];
                list.Add(new BoneSpec { Name = lr + fn + "Proximal", Parent = lr + "Hand", HumanName = lr + " " + fn + " Proximal", WorldPos = new Vector3(side * 0.80f, 1.45f, z) });
                list.Add(new BoneSpec { Name = lr + fn + "Intermediate", Parent = lr + fn + "Proximal", HumanName = lr + " " + fn + " Intermediate", WorldPos = new Vector3(side * 0.84f, 1.45f, z) });
                list.Add(new BoneSpec { Name = lr + fn + "Distal", Parent = lr + fn + "Intermediate", HumanName = lr + " " + fn + " Distal", WorldPos = new Vector3(side * 0.87f, 1.45f, z) });
            }
        }

        return list;
    }

    private static List<BoneSpec> FilterRig(List<BoneSpec> full, HashSet<string> omit)
    {
        var byName = new Dictionary<string, BoneSpec>();
        foreach (var b in full) byName[b.Name] = b;
        var outList = new List<BoneSpec>();
        foreach (var b in full)
        {
            if (omit.Contains(b.Name)) continue;
            string p = b.Parent;
            while (!string.IsNullOrEmpty(p) && omit.Contains(p))
            {
                p = byName[p].Parent;
            }
            var copy = b;
            copy.Parent = p;
            outList.Add(copy);
        }
        return outList;
    }

    private static Dictionary<string, int> BuildMuscleIndex()
    {
        var map = new Dictionary<string, int>();
        for (int i = 0; i < HumanTrait.MuscleCount; i++)
        {
            map[HumanTrait.MuscleName[i]] = i;
        }
        return map;
    }

    private static List<(string Name, Vector3 BodyDelta, Quaternion BodyRot, Dictionary<string, float> Muscles)> BuildTestPoses()
    {
        return new List<(string, Vector3, Quaternion, Dictionary<string, float>)>
        {
            ("neutral", Vector3.zero, Quaternion.identity, new Dictionary<string, float>()),
            ("spine_chest_bend", Vector3.zero, Quaternion.identity, new Dictionary<string, float>
            {
                { "Spine Front-Back", 0.45f }, { "Spine Left-Right", -0.30f }, { "Spine Twist Left-Right", 0.35f },
                { "Chest Front-Back", -0.25f }, { "Chest Left-Right", 0.40f }, { "Chest Twist Left-Right", -0.50f },
                { "UpperChest Front-Back", 0.30f }, { "UpperChest Left-Right", -0.20f }, { "UpperChest Twist Left-Right", 0.25f },
            }),
            ("neck_head_look", Vector3.zero, Quaternion.identity, new Dictionary<string, float>
            {
                { "Neck Nod Down-Up", -0.40f }, { "Neck Tilt Left-Right", 0.35f }, { "Neck Turn Left-Right", -0.55f },
                { "Head Nod Down-Up", 0.50f }, { "Head Tilt Left-Right", -0.30f }, { "Head Turn Left-Right", 0.45f },
                { "Jaw Close", -0.60f }, { "Left Eye Down-Up", 0.30f }, { "Right Eye In-Out", -0.25f },
            }),
            ("arms_raise_twist", Vector3.zero, Quaternion.identity, new Dictionary<string, float>
            {
                { "Left Shoulder Down-Up", 0.40f }, { "Left Shoulder Front-Back", -0.30f },
                { "Left Arm Down-Up", 0.55f }, { "Left Arm Front-Back", 0.35f }, { "Left Arm Twist In-Out", 0.60f },
                { "Left Forearm Stretch", -0.45f }, { "Left Forearm Twist In-Out", -0.50f },
                { "Left Hand Down-Up", 0.35f }, { "Left Hand In-Out", -0.40f },
                { "Right Shoulder Down-Up", -0.25f }, { "Right Shoulder Front-Back", 0.45f },
                { "Right Arm Down-Up", -0.40f }, { "Right Arm Front-Back", -0.50f }, { "Right Arm Twist In-Out", -0.55f },
                { "Right Forearm Stretch", -0.65f }, { "Right Forearm Twist In-Out", 0.40f },
                { "Right Hand Down-Up", -0.30f }, { "Right Hand In-Out", 0.50f },
            }),
            ("arms_extreme_limits", Vector3.zero, Quaternion.identity, new Dictionary<string, float>
            {
                { "Left Arm Down-Up", 0.95f }, { "Left Arm Front-Back", -0.90f }, { "Left Arm Twist In-Out", 0.90f },
                { "Left Forearm Stretch", -0.95f }, { "Left Forearm Twist In-Out", 0.90f },
                { "Right Arm Down-Up", -0.95f }, { "Right Arm Front-Back", 0.90f }, { "Right Arm Twist In-Out", -0.90f },
                { "Right Forearm Stretch", 0.85f }, { "Right Forearm Twist In-Out", -0.90f },
            }),
            ("legs_stride", Vector3.zero, Quaternion.identity, new Dictionary<string, float>
            {
                { "Left Upper Leg Front-Back", 0.60f }, { "Left Upper Leg In-Out", -0.25f }, { "Left Upper Leg Twist In-Out", 0.35f },
                { "Left Lower Leg Stretch", -0.55f }, { "Left Lower Leg Twist In-Out", -0.30f },
                { "Left Foot Up-Down", 0.40f }, { "Left Foot Twist In-Out", -0.35f }, { "Left Toes Up-Down", 0.50f },
                { "Right Upper Leg Front-Back", -0.45f }, { "Right Upper Leg In-Out", 0.20f }, { "Right Upper Leg Twist In-Out", -0.40f },
                { "Right Lower Leg Stretch", -0.35f }, { "Right Lower Leg Twist In-Out", 0.25f },
                { "Right Foot Up-Down", -0.50f }, { "Right Foot Twist In-Out", 0.30f }, { "Right Toes Up-Down", -0.45f },
            }),
            ("fingers_curl_spread", Vector3.zero, Quaternion.identity, new Dictionary<string, float>
            {
                { "Left Thumb 1 Stretched", -0.40f }, { "Left Thumb Spread", 0.55f }, { "Left Thumb 2 Stretched", -0.60f }, { "Left Thumb 3 Stretched", -0.50f },
                { "Left Index 1 Stretched", -0.70f }, { "Left Index Spread", 0.45f }, { "Left Index 2 Stretched", -0.80f }, { "Left Index 3 Stretched", -0.65f },
                { "Left Middle 1 Stretched", -0.35f }, { "Left Middle Spread", -0.25f }, { "Left Middle 2 Stretched", -0.40f }, { "Left Middle 3 Stretched", -0.30f },
                { "Right Ring 1 Stretched", -0.55f }, { "Right Ring Spread", 0.35f }, { "Right Ring 2 Stretched", -0.75f }, { "Right Ring 3 Stretched", -0.60f },
                { "Right Little 1 Stretched", -0.80f }, { "Right Little Spread", -0.50f }, { "Right Little 2 Stretched", -0.85f }, { "Right Little 3 Stretched", -0.70f },
            }),
            ("body_root_yaw_pitch_roll", new Vector3(0.35f, -0.12f, 0.80f), Quaternion.Euler(12f, 35f, -8f), new Dictionary<string, float>
            {
                { "Spine Front-Back", 0.25f }, { "Chest Twist Left-Right", 0.30f },
                { "Left Arm Down-Up", 0.30f }, { "Right Upper Leg Front-Back", 0.40f },
            }),
            ("asymmetric_full_body", new Vector3(-0.20f, 0.05f, 0.45f), Quaternion.Euler(-6f, -48f, 10f), new Dictionary<string, float>
            {
                { "Spine Front-Back", -0.20f }, { "Spine Left-Right", 0.25f }, { "Spine Twist Left-Right", -0.30f },
                { "Chest Front-Back", 0.35f }, { "Chest Twist Left-Right", 0.40f },
                { "UpperChest Front-Back", -0.15f }, { "Neck Turn Left-Right", 0.30f }, { "Head Nod Down-Up", -0.25f },
                { "Left Shoulder Down-Up", 0.30f }, { "Left Arm Down-Up", 0.45f }, { "Left Arm Front-Back", 0.50f }, { "Left Arm Twist In-Out", -0.35f },
                { "Left Forearm Stretch", -0.60f }, { "Left Forearm Twist In-Out", 0.45f }, { "Left Hand Down-Up", -0.20f },
                { "Right Shoulder Front-Back", -0.35f }, { "Right Arm Down-Up", -0.55f }, { "Right Arm Front-Back", -0.25f }, { "Right Arm Twist In-Out", 0.50f },
                { "Right Forearm Stretch", -0.30f }, { "Right Forearm Twist In-Out", -0.40f }, { "Right Hand In-Out", 0.35f },
                { "Left Upper Leg Front-Back", 0.50f }, { "Left Upper Leg Twist In-Out", -0.20f }, { "Left Lower Leg Stretch", -0.45f }, { "Left Foot Up-Down", 0.25f },
                { "Right Upper Leg Front-Back", -0.35f }, { "Right Upper Leg In-Out", 0.30f }, { "Right Lower Leg Stretch", -0.55f }, { "Right Foot Twist In-Out", -0.25f },
                { "Left Index 1 Stretched", -0.50f }, { "Right Thumb Spread", 0.40f },
            }),
            ("elbow_near_straight_twist", Vector3.zero, Quaternion.identity, new Dictionary<string, float>
            {
                { "Left Arm Down-Up", 0.20f }, { "Left Arm Twist In-Out", 0.75f },
                { "Left Forearm Stretch", 0.98f }, { "Left Forearm Twist In-Out", -0.65f },
                { "Right Arm Twist In-Out", -0.70f }, { "Right Forearm Stretch", 0.99f }, { "Right Forearm Twist In-Out", 0.70f },
            }),
        };
    }

    private static string F(float v) => v.ToString("R", CultureInfo.InvariantCulture);
    private static string V3(Vector3 v) => $"[{F(v.x)},{F(v.y)},{F(v.z)}]";
    private static string Q4(Quaternion q) => $"[{F(q.x)},{F(q.y)},{F(q.z)},{F(q.w)}]";
    private static string Esc(string s) => "\"" + s.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";

    public static void Run()
    {
        string outPath = Environment.GetEnvironmentVariable("DOTANIM_GOLDEN_OUT");
        if (string.IsNullOrEmpty(outPath))
        {
            outPath = Path.Combine(Directory.GetCurrentDirectory(), "unity6_humanpose_golden.json");
        }

        var full = BuildFull55Specs();
        var muscleIdx = BuildMuscleIndex();
        var testPoses = BuildTestPoses();

        var rigs = new List<(string Name, List<BoneSpec> Specs, float ArmTwist, float ForeArmTwist, float UpperLegTwist, float LowerLegTwist)>
        {
            ("full_55_default", full, 0.5f, 0.5f, 0.5f, 0.5f),
            ("full_55_zero_twist", full, 0.0f, 0.0f, 0.0f, 0.0f),
            ("folded_no_upperchest_no_neck", FilterRig(full, new HashSet<string> { "UpperChest", "Neck" }), 0.5f, 0.5f, 0.5f, 0.5f),
            ("folded_no_shoulders", FilterRig(full, new HashSet<string> { "LeftShoulder", "RightShoulder" }), 0.5f, 0.5f, 0.5f, 0.5f),
        };

        var sb = new StringBuilder();
        sb.Append("{\n");
        sb.Append($"  \"unity_version\": {Esc(Application.unityVersion)},\n");
        sb.Append("  \"muscle_names\": [");
        for (int i = 0; i < HumanTrait.MuscleCount; i++)
        {
            if (i > 0) sb.Append(",");
            sb.Append(Esc(HumanTrait.MuscleName[i]));
        }
        sb.Append("],\n");
        sb.Append("  \"rigs\": [\n");

        for (int r = 0; r < rigs.Count; r++)
        {
            var rigSpec = rigs[r];
            var rootGo = new GameObject(rigSpec.Name);
            rootGo.transform.position = Vector3.zero;
            rootGo.transform.rotation = Quaternion.identity;
            rootGo.transform.localScale = Vector3.one;

            var nodes = new Dictionary<string, Transform>();
            var skeletonBones = new List<SkeletonBone>
            {
                new SkeletonBone { name = rootGo.name, position = Vector3.zero, rotation = Quaternion.identity, scale = Vector3.one }
            };
            var humanBones = new List<HumanBone>();

            foreach (var b in rigSpec.Specs)
            {
                var go = new GameObject(b.Name);
                Transform parentTf = string.IsNullOrEmpty(b.Parent) ? rootGo.transform : nodes[b.Parent];
                go.transform.SetParent(parentTf, false);
                go.transform.position = b.WorldPos;
                go.transform.rotation = Quaternion.identity;
                go.transform.localScale = Vector3.one;
                nodes[b.Name] = go.transform;

                skeletonBones.Add(new SkeletonBone
                {
                    name = b.Name,
                    position = go.transform.localPosition,
                    rotation = go.transform.localRotation,
                    scale = go.transform.localScale,
                });
                if (!string.IsNullOrEmpty(b.HumanName))
                {
                    humanBones.Add(new HumanBone
                    {
                        boneName = b.Name,
                        humanName = b.HumanName,
                        limit = new HumanLimit { useDefaultValues = true },
                    });
                }
            }

            var desc = new HumanDescription
            {
                human = humanBones.ToArray(),
                skeleton = skeletonBones.ToArray(),
                upperArmTwist = rigSpec.ArmTwist,
                lowerArmTwist = rigSpec.ForeArmTwist,
                upperLegTwist = rigSpec.UpperLegTwist,
                lowerLegTwist = rigSpec.LowerLegTwist,
                armStretch = 0.05f,
                legStretch = 0.05f,
                feetSpacing = 0.0f,
                hasTranslationDoF = false,
            };

            Avatar avatar = AvatarBuilder.BuildHumanAvatar(rootGo, desc);
            if (avatar == null || !avatar.isValid || !avatar.isHuman)
            {
                throw new Exception($"Failed to build valid Human Avatar for {rigSpec.Name}");
            }

            var handler = new HumanPoseHandler(avatar, rootGo.transform);
            var neutralPose = new HumanPose();
            handler.GetHumanPose(ref neutralPose);
            Vector3 neutralBodyPos = neutralPose.bodyPosition;
            Quaternion neutralBodyRot = neutralPose.bodyRotation;

            // Measure effective Unity humanScale from neutral bodyPosition / Hips height.
            if (r > 0) sb.Append(",\n");
            sb.Append("    {\n");
            sb.Append($"      \"name\": {Esc(rigSpec.Name)},\n");
            sb.Append($"      \"twist\": {{\"upper_arm\": {F(rigSpec.ArmTwist)}, \"lower_arm\": {F(rigSpec.ForeArmTwist)}, \"upper_leg\": {F(rigSpec.UpperLegTwist)}, \"lower_leg\": {F(rigSpec.LowerLegTwist)}}},\n");
            sb.Append($"      \"neutral_body_pos\": {V3(neutralBodyPos)},\n");
            sb.Append($"      \"neutral_body_rot_xyzw\": {Q4(neutralBodyRot)},\n");

            sb.Append("      \"rest_bones\": [\n");
            for (int i = 0; i < rigSpec.Specs.Count; i++)
            {
                var b = rigSpec.Specs[i];
                var tf = nodes[b.Name];
                if (i > 0) sb.Append(",\n");
                sb.Append($"        {{\"name\": {Esc(b.Name)}, \"parent\": {Esc(b.Parent)}, \"human_name\": {Esc(b.HumanName)}, \"local_pos\": {V3(tf.localPosition)}, \"local_rot_xyzw\": {Q4(tf.localRotation)}, \"world_pos\": {V3(tf.position)}, \"world_rot_xyzw\": {Q4(tf.rotation)}}}");
            }
            sb.Append("\n      ],\n");

            sb.Append("      \"poses\": [\n");
            for (int p = 0; p < testPoses.Count; p++)
            {
                var tp = testPoses[p];
                var pose = new HumanPose
                {
                    bodyPosition = neutralBodyPos + tp.BodyDelta,
                    bodyRotation = tp.BodyRot * neutralBodyRot,
                    muscles = new float[HumanTrait.MuscleCount],
                };
                foreach (var kv in tp.Muscles)
                {
                    if (!muscleIdx.TryGetValue(kv.Key, out int idx))
                    {
                        throw new Exception($"Unknown muscle name: {kv.Key}");
                    }
                    pose.muscles[idx] = kv.Value;
                }

                handler.SetHumanPose(ref pose);

                // Read back Unity's own round-trip HumanPose (captures clamping/folding/body recomputation)
                var readback = new HumanPose();
                handler.GetHumanPose(ref readback);

                if (p > 0) sb.Append(",\n");
                sb.Append("        {\n");
                sb.Append($"          \"name\": {Esc(tp.Name)},\n");
                sb.Append($"          \"input_body_pos\": {V3(pose.bodyPosition)},\n");
                sb.Append($"          \"input_body_rot_xyzw\": {Q4(pose.bodyRotation)},\n");
                sb.Append("          \"input_muscles\": {");
                bool firstM = true;
                foreach (var kv in tp.Muscles)
                {
                    if (!firstM) sb.Append(", ");
                    firstM = false;
                    sb.Append($"{Esc(kv.Key)}: {F(kv.Value)}");
                }
                sb.Append("},\n");
                sb.Append($"          \"unity_readback_body_pos\": {V3(readback.bodyPosition)},\n");
                sb.Append($"          \"unity_readback_body_rot_xyzw\": {Q4(readback.bodyRotation)},\n");
                sb.Append("          \"unity_readback_muscles\": [");
                for (int i = 0; i < readback.muscles.Length; i++)
                {
                    if (i > 0) sb.Append(",");
                    sb.Append(F(readback.muscles[i]));
                }
                sb.Append("],\n");
                sb.Append("          \"bones\": {\n");
                for (int i = 0; i < rigSpec.Specs.Count; i++)
                {
                    var b = rigSpec.Specs[i];
                    var tf = nodes[b.Name];
                    if (i > 0) sb.Append(",\n");
                    sb.Append($"            {Esc(b.Name)}: {{\"local_pos\": {V3(tf.localPosition)}, \"local_rot_xyzw\": {Q4(tf.localRotation)}, \"world_pos\": {V3(tf.position)}, \"world_rot_xyzw\": {Q4(tf.rotation)}}}");
                }
                sb.Append("\n          }\n");
                sb.Append("        }");
            }
            sb.Append("\n      ]\n");
            sb.Append("    }");

            handler.Dispose();
            UnityEngine.Object.DestroyImmediate(avatar);
            UnityEngine.Object.DestroyImmediate(rootGo);
        }

        sb.Append("\n  ]\n}\n");
        Directory.CreateDirectory(Path.GetDirectoryName(outPath));
        File.WriteAllText(outPath, sb.ToString(), new UTF8Encoding(false));
        Debug.Log($"DOTANIM_GOLDEN_OK: wrote {outPath} ({new FileInfo(outPath).Length} bytes)");
    }
}

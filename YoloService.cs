using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;
using SixLabors.ImageSharp.Drawing.Processing;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

using SixImage = SixLabors.ImageSharp.Image;
using SixColor = SixLabors.ImageSharp.Color;
using SixPoint = SixLabors.ImageSharp.Point;

namespace DeteccionHojasJitomate.Services
{
    public class YoloService
    {
        const int IMG_SIZE = 640;
        const float SCORE_THR = 0.05f;
        const float NMS_IOU_THR = 0.45f;

        static readonly string[] CLASSES = new[] { "hoja" };

        private readonly InferenceSession _session;

        public YoloService()
        {
            var onnxPath = EnsureModelOnDisk("best.onnx");

            // Opciones de sesión optimizadas para CPU de Android
            var options = new SessionOptions();
            options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
            options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

            _session = new InferenceSession(onnxPath, options);
        }

        public Task<List<DetectionResult>> PredictAsync(string imagePath)
        {
            var results = new List<DetectionResult>();
            if (string.IsNullOrWhiteSpace(imagePath) || !File.Exists(imagePath))
                return Task.FromResult(results);

            using var imgOrig = SixImage.Load<Rgb24>(imagePath);
            int w0 = imgOrig.Width;
            int h0 = imgOrig.Height;

            float r = Math.Min((float)IMG_SIZE / w0, (float)IMG_SIZE / h0);
            int newW = (int)Math.Round(w0 * r);
            int newH = (int)Math.Round(h0 * r);
            float padW = (IMG_SIZE - newW) / 2f;
            float padH = (IMG_SIZE - newH) / 2f;

            using var canvas = new Image<Rgb24>(IMG_SIZE, IMG_SIZE);
            canvas.Mutate(x =>
            {
                x.Fill(SixColor.FromRgb(114, 114, 114));
                using var resized = imgOrig.Clone(op => op.Resize(newW, newH));
                x.DrawImage(resized, new SixPoint((int)padW, (int)padH), 1f);
            });

            var input = new DenseTensor<float>(new[] { 1, 3, IMG_SIZE, IMG_SIZE });
            canvas.ProcessPixelRows(a =>
            {
                for (int y = 0; y < a.Height; y++)
                {
                    var row = a.GetRowSpan(y);
                    for (int x = 0; x < a.Width; x++)
                    {
                        ref var p = ref row[x];
                        input[0, 0, y, x] = p.R / 255f;
                        input[0, 1, y, x] = p.G / 255f;
                        input[0, 2, y, x] = p.B / 255f;
                    }
                }
            });

            string inputName = _session.InputMetadata.Keys.First();
            var ortInputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, input) };
            using var ortOutputs = _session.Run(ortInputs);

            var raw = ortOutputs.First().AsTensor<float>();
            var dims = raw.Dimensions.ToArray();

            int numPred, feat;
            bool transposed;
            if (dims.Length == 3 && dims[1] >= 5) { transposed = true; feat = dims[1]; numPred = dims[2]; }
            else if (dims.Length == 3 && dims[2] >= 5) { transposed = false; feat = dims[2]; numPred = dims[1]; }
            else return Task.FromResult(results);

            var candidates = new List<(float x, float y, float w, float h, int cls, float conf)>(256);

            for (int i = 0; i < numPred; i++)
            {
                float cx = transposed ? raw[0, 0, i] : raw[0, i, 0];
                float cy = transposed ? raw[0, 1, i] : raw[0, i, 1];
                float w = transposed ? raw[0, 2, i] : raw[0, i, 2];
                float h = transposed ? raw[0, 3, i] : raw[0, i, 3];

                int bestC = -1;
                float bestS = 0f;
                int clsCount = feat - 4;

                for (int c = 0; c < clsCount; c++)
                {
                    float s = transposed ? raw[0, 4 + c, i] : raw[0, i, 4 + c];
                    if (s > bestS) { bestS = s; bestC = c; }
                }

                if (bestS < SCORE_THR) continue;

                float x1 = cx - w / 2f;
                float y1 = cy - h / 2f;
                float x2 = cx + w / 2f;
                float y2 = cy + h / 2f;

                x1 = (x1 - padW) / r;
                y1 = (y1 - padH) / r;
                x2 = (x2 - padW) / r;
                y2 = (y2 - padH) / r;

                x1 = Math.Clamp(x1, 0f, (float)w0);
                y1 = Math.Clamp(y1, 0f, (float)h0);
                x2 = Math.Clamp(x2, 0f, (float)w0);
                y2 = Math.Clamp(y2, 0f, (float)h0);

                candidates.Add((x1, y1, x2 - x1, y2 - y1, bestC, bestS));
            }

            var finalDets = NmsPerClass(candidates, NMS_IOU_THR);
            foreach (var d in finalDets)
            {
                string label = (d.cls >= 0 && d.cls < CLASSES.Length) ? CLASSES[d.cls] : $"Enfermedad_{d.cls}";
                results.Add(new DetectionResult
                {
                    Label = label,
                    Confidence = d.conf,
                    X1 = d.x,
                    Y1 = d.y,
                    X2 = d.x + d.w,
                    Y2 = d.y + d.h
                });
            }

            return Task.FromResult(results);
        }

        public string DrawDetections(string imagePath, List<DetectionResult> dets, string? savePath = null)
        {
            if (string.IsNullOrWhiteSpace(imagePath) || !File.Exists(imagePath))
                throw new FileNotFoundException(imagePath);

            savePath ??= Path.Combine(FileSystem.CacheDirectory, $"det_{Path.GetFileName(imagePath)}");

            using var image = SixImage.Load<Rgb24>(imagePath);

            foreach (var d in dets)
            {
                var rect = new RectangleF(d.X1, d.Y1, d.X2 - d.X1, d.Y2 - d.Y1);
                image.Mutate(ctx =>
                {
                    ctx.Draw(SixColor.Red, 4f, rect);
                });
            }

            image.Save(savePath);
            return savePath;
        }

        private static string EnsureModelOnDisk(string fileNameInRaw)
        {
            var target = Path.Combine(FileSystem.AppDataDirectory, fileNameInRaw);
            if (!File.Exists(target))
            {
                using var src = FileSystem.OpenAppPackageFileAsync(fileNameInRaw).Result;
                using var dst = File.Create(target);
                src.CopyTo(dst);
            }
            return target;
        }

        private static List<(float x, float y, float w, float h, int cls, float conf)> NmsPerClass(
            List<(float x, float y, float w, float h, int cls, float conf)> dets, float iouThr)
        {
            var output = new List<(float, float, float, float, int, float)>();
            foreach (var g in dets.GroupBy(d => d.cls))
            {
                var list = g.OrderByDescending(d => d.conf).ToList();
                while (list.Count > 0)
                {
                    var cur = list[0];
                    output.Add(cur);
                    list.RemoveAt(0);
                    list = list.Where(d => IoU(cur, d) < iouThr).ToList();
                }
            }
            return output;
        }

        private static float IoU((float x, float y, float w, float h, int cls, float conf) a,
                                 (float x, float y, float w, float h, int cls, float conf) b)
        {
            float ax1 = a.x, ay1 = a.y, ax2 = a.x + a.w, ay2 = a.y + a.h;
            float bx1 = b.x, by1 = b.y, bx2 = b.x + b.w, by2 = b.y + b.h;
            float interW = Math.Max(0, Math.Min(ax2, bx2) - Math.Max(ax1, bx1));
            float interH = Math.Max(0, Math.Min(ay2, by2) - Math.Max(ay1, ay1));
            float inter = interW * interH;
            float union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter + 1e-6f;
            return inter / union;
        }
    }
}
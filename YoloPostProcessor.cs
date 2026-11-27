using System;
using System.Collections.Generic;
using System.Linq;

namespace DeteccionHojasJitomate.Services
{
    // Definimos la clase de resultado directamente para evitar que pida referencias externas
    public class DetectionResult
    {
        public string Label { get; set; } = string.Empty;
        public float Confidence { get; set; }
        public float X1 { get; set; }
        public float Y1 { get; set; }
        public float X2 { get; set; }
        public float Y2 { get; set; }
    }

    public class YoloPostProcessor
    {
        private readonly string[] _classLabels;
        private const float CONF_THRESHOLD = 0.4f; // confianza mínima
        private const float IOU_THRESHOLD = 0.45f; // umbral para NMS

        public YoloPostProcessor(string[] classLabels)
        {
            _classLabels = classLabels;
        }

        public List<DetectionResult> Process(float[] output)
        {
            var results = new List<DetectionResult>();

            int numClasses = _classLabels.Length;
            int elementsPerDetection = 5 + numClasses; // [x, y, w, h, conf, classes...]

            if (elementsPerDetection == 0) return results;

            int numDetections = output.Length / elementsPerDetection;

            for (int i = 0; i < numDetections; i++)
            {
                int offset = i * elementsPerDetection; // Corregido
                float conf = output[offset + 4];

                if (conf < CONF_THRESHOLD)
                    continue;

                // Obtener clase con mayor score
                float maxClassScore = -1;
                int classIndex = -1;
                for (int c = 0; c < numClasses; c++)
                {
                    float score = output[offset + 5 + c];
                    if (score > maxClassScore)
                    {
                        maxClassScore = score;
                        classIndex = c;
                    }
                }

                float finalScore = conf * maxClassScore; // Corregido
                if (finalScore > CONF_THRESHOLD && classIndex >= 0)
                {
                    results.Add(new DetectionResult
                    {
                        Label = _classLabels[classIndex],
                        Confidence = finalScore
                    });
                }
            }

            // Ordenamos de mayor a menor confianza
            return results.OrderByDescending(r => r.Confidence).ToList();
        }
    }
}


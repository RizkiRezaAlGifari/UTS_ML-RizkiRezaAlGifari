using System;
using System.IO;
using Microsoft.ML;
using Microsoft.ML.Data;

namespace HoaxDetectApp
{
    class Program
    {
        public class NewsData
        {
            [LoadColumn(0)] public float Id { get; set; }
            [LoadColumn(1)] public string? Title { get; set; }
            [LoadColumn(2)] public string? Content { get; set; }
            [LoadColumn(3)] public string? Label { get; set; }
        }

        public class NewsPrediction
        {
            [ColumnName("PredictedLabel")] public string? PredictedLabel { get; set; }
            public float[]? Score { get; set; }
        }

        static void Main(string[] args)
        {
            var mlContext = new MLContext();

            string dataPath = Path.Combine(Environment.CurrentDirectory, "data", "train.csv");
            if (!File.Exists(dataPath))
            {
                Console.WriteLine("File dataset tidak ditemukan! Pastikan train.csv ada di folder data/");
                return;
            }

            IDataView dataView = mlContext.Data.LoadFromTextFile<NewsData>(
                path: dataPath, hasHeader: true, separatorChar: ',');

            var split = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2);

            var pipeline = mlContext.Transforms.Conversion.MapValueToKey("Label", "Label")
                .Append(mlContext.Transforms.Text.FeaturizeText("TitleFeaturized", "Title"))
                .Append(mlContext.Transforms.Text.FeaturizeText("ContentFeaturized", "Content"))
                .Append(mlContext.Transforms.Concatenate("Features", "TitleFeaturized", "ContentFeaturized"))
                .Append(mlContext.MulticlassClassification.Trainers.SdcaMaximumEntropy("Label", "Features"))
                .Append(mlContext.Transforms.Conversion.MapKeyToValue("PredictedLabel"));

            Console.WriteLine("Sedang melatih model...");
            var model = pipeline.Fit(split.TrainSet);

            var predictions = model.Transform(split.TestSet);
            var metrics = mlContext.MulticlassClassification.Evaluate(predictions);

            Console.WriteLine("===== HASIL EVALUASI MODEL =====");
            Console.WriteLine($"Akurasi (Macro): {metrics.MacroAccuracy:P2}");
            Console.WriteLine($"Akurasi (Micro): {metrics.MicroAccuracy:P2}");
            Console.WriteLine($"LogLoss: {metrics.LogLoss:F2}");
            Console.WriteLine("================================");

            string modelPath = Path.Combine(Environment.CurrentDirectory, "model.zip");
            mlContext.Model.Save(model, split.TrainSet.Schema, modelPath);
            Console.WriteLine($"Model tersimpan di: {modelPath}");

            var predEngine = mlContext.Model.CreatePredictionEngine<NewsData, NewsPrediction>(model);

            var sample = new NewsData
            {
                Title = "Pemerintah Akan Bagikan Uang Tunai",
                Content = "Pesan ini menyebutkan bahwa seluruh warga akan mendapat uang tanpa verifikasi"
            };

            var result = predEngine.Predict(sample);
            Console.WriteLine($"Berita: {sample.Title}");
            Console.WriteLine($"Prediksi: {result.PredictedLabel}");

            string outputPath = Path.Combine(Environment.CurrentDirectory, "hasil_prediksi.txt");
            File.WriteAllText(outputPath, $"Akurasi: {metrics.MacroAccuracy:P2}Prediksi Contoh: {result.PredictedLabel}");
            Console.WriteLine($"Hasil juga disimpan di: {outputPath}");
        }
    }
}

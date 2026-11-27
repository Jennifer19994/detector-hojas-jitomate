using DeteccionHojasJitomate.Services;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.Processing;
using SixImage = SixLabors.ImageSharp.Image;
using SixResizeMode = SixLabors.ImageSharp.Processing.ResizeMode;
using SixSize = SixLabors.ImageSharp.Size;

namespace DeteccionHojasJitomate;

public partial class MainPage : ContentPage
{
    private YoloService? _yoloService;
    private readonly ApiSecurityService _apiService = new ApiSecurityService();
    private string? _localImagePath;

    public MainPage()
    {
        InitializeComponent();

        // Cargar el modelo ONNX en segundo plano inmediatamente al iniciar la pantalla
        Task.Run(() =>
        {
            try
            {
                _yoloService = new YoloService();
            }
            catch (Exception ex)
            {
                MainThread.BeginInvokeOnMainThread(() =>
                {
                    DisplayAlert("Error", $"No se cargó el modelo: {ex.Message}", "OK");
                });
            }
        });
    }

    private async void OnCameraClicked(object sender, EventArgs e)
    {
        try
        {
            var cameraStatus = await Permissions.CheckStatusAsync<Permissions.Camera>();
            if (cameraStatus != PermissionStatus.Granted)
            {
                cameraStatus = await Permissions.RequestAsync<Permissions.Camera>();
            }

            if (cameraStatus != PermissionStatus.Granted) return;

            var photo = await MediaPicker.Default.CapturePhotoAsync();
            if (photo == null) return;

            string targetPath = Path.Combine(FileSystem.CacheDirectory, $"cam_{Guid.NewGuid()}.jpg");

            // Redimensionar directamente desde el Stream de la cámara a 640px en 1 solo paso rápido
            await Task.Run(async () =>
            {
                using var stream = await photo.OpenReadAsync();
                using var image = SixImage.Load(stream);

                image.Mutate(x => x.AutoOrient().Resize(new ResizeOptions
                {
                    Size = new SixSize(640, 640),
                    Mode = SixResizeMode.Max
                }));

                image.Save(targetPath);
            });

            _localImagePath = targetPath;

            // Mostrar inmediatamente la foto procesada
            SelectedImage.Source = ImageSource.FromFile(_localImagePath);
        }
        catch (Exception ex)
        {
            await DisplayAlert("Error de Cámara", ex.Message, "OK");
        }
    }

    private async void OnGalleryClicked(object sender, EventArgs e)
    {
        try
        {
            var photo = await MediaPicker.Default.PickPhotoAsync();
            if (photo == null) return;

            string targetPath = Path.Combine(FileSystem.CacheDirectory, $"gal_{Guid.NewGuid()}.jpg");

            await Task.Run(async () =>
            {
                using var stream = await photo.OpenReadAsync();
                using var image = SixImage.Load(stream);

                image.Mutate(x => x.AutoOrient().Resize(new ResizeOptions
                {
                    Size = new SixSize(640, 640),
                    Mode = SixResizeMode.Max
                }));

                image.Save(targetPath);
            });

            _localImagePath = targetPath;
            SelectedImage.Source = ImageSource.FromFile(_localImagePath);
        }
        catch (Exception ex)
        {
            await DisplayAlert("Error de Galería", ex.Message, "OK");
        }
    }

    private async void OnDetectClicked(object sender, EventArgs e)
    {
        if (string.IsNullOrEmpty(_localImagePath) || !File.Exists(_localImagePath))
        {
            await DisplayAlert("Aviso", "Primero toma una foto o selecciona una de la galería.", "OK");
            return;
        }

        if (_yoloService == null)
        {
            await DisplayAlert("Error", "El modelo se está cargando, reintenta en un momento.", "OK");
            return;
        }

        try
        {
            // Enviar imagen al servidor FastAPI validando HTTPS, JWT y Rate Limiting
            await _apiService.ValidarYEnviarImagenAsync(_localImagePath);

            // Ejecutar la inferencia de forma asíncrona no bloqueante
            var (detecciones, rutaImagenProcesada) = await Task.Run(async () =>
            {
                var dets = await _yoloService.PredictAsync(_localImagePath);
                string? savePath = null;
                if (dets != null && dets.Count > 0)
                {
                    savePath = _yoloService.DrawDetections(_localImagePath, dets);
                }
                return (dets, savePath);
            });

            if (detecciones == null || detecciones.Count == 0)
            {
                await DisplayAlert("Resultado", "No se detectaron manchas u hojas en la imagen.", "OK");
                return;
            }

            // Cambiar la imagen de forma instantánea
            SelectedImage.Source = ImageSource.FromFile(rutaImagenProcesada);

            await DisplayAlert("Éxito", $"Se detectaron {detecciones.Count} elementos.", "OK");
        }
        catch (Exception ex)
        {
            await DisplayAlert("Error en Detección", ex.Message, "OK");
        }
    }
}
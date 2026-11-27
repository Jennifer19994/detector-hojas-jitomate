using System.Net;
using System.Net.Http.Headers;
using System.Text.Json;

namespace DeteccionHojasJitomate.Services
{
    public class ApiSecurityService
    {
        // 1. MITIGACIÓN CRÍTICA 1: Comunicación cifrada mediante HTTPS
        // (Reemplaza esta URL si reinicias el túnel de Cloudflare)
        private const string BaseUrl = "https://priorities-testimonials-cad-colors.trycloudflare.com/docs";

        // Credenciales de la aplicación para solicitar el token JWT
        private const string ClientId = "maui_jitomate_app";
        private const string ClientSecret = "ClaveSeguraJitomate2026!";

        private readonly HttpClient _httpClient;

        public ApiSecurityService()
        {
            // Usa el manejador nativo de Android (valida certificados SSL/TLS reales,
            // rechazando certificados inválidos o no confiables automáticamente)
            _httpClient = new HttpClient
            {
                BaseAddress = new Uri(BaseUrl),
                Timeout = TimeSpan.FromSeconds(20)
            };
        }

        // 2. MITIGACIÓN CRÍTICA 2: Obtener y almacenar de forma segura el token JWT
        public async Task<string> ObtenerTokenAsync()
        {
            // Revisar si ya tenemos un token guardado en el almacenamiento seguro de Android
            string? tokenGuardado = await SecureStorage.Default.GetAsync("jwt_token");
            if (!string.IsNullOrEmpty(tokenGuardado))
            {
                return tokenGuardado;
            }

            var response = await _httpClient.PostAsync(
                $"/token?client_id={ClientId}&client_secret={ClientSecret}", null);

            if (!response.IsSuccessStatusCode)
            {
                throw new Exception("No autorizado: No se pudo obtener el token JWT del servidor.");
            }

            string json = await response.Content.ReadAsStringAsync();
            using var doc = JsonDocument.Parse(json);
            string token = doc.RootElement.GetProperty("access_token").GetString()
                           ?? throw new Exception("Respuesta de token vacía.");

            // Guardar en SecureStorage (cifrado por el Keystore de Android)
            await SecureStorage.Default.SetAsync("jwt_token", token);
            return token;
        }

        // Enviar la imagen a /predict protegido por HTTPS + JWT + Rate Limiting
        public async Task<string> ValidarYEnviarImagenAsync(string imagePath)
        {
            string token = await ObtenerTokenAsync();

            using var content = new MultipartFormDataContent();
            await using var fileStream = File.OpenRead(imagePath);
            using var streamContent = new StreamContent(fileStream);
            streamContent.Headers.ContentType = new MediaTypeHeaderValue("image/jpeg");
            content.Add(streamContent, "file", Path.GetFileName(imagePath));

            using var request = new HttpRequestMessage(HttpMethod.Post, "/predict")
            {
                Content = content
            };
            // Incluir el encabezado Authorization: Bearer <token>
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);

            var response = await _httpClient.SendAsync(request);

            // Si el token expiró (401), lo borramos y pedimos uno nuevo automáticamente
            if (response.StatusCode == HttpStatusCode.Unauthorized)
            {
                SecureStorage.Default.Remove("jwt_token");
                throw new Exception("Sesión expirada o token inválido (HTTP 401). Intenta de nuevo.");
            }

            // 3. MITIGACIÓN CRÍTICA 3: Manejo de límite de peticiones (Rate Limiting 429)
            if (response.StatusCode == HttpStatusCode.TooManyRequests)
            {
                throw new Exception("Límite de peticiones excedido (HTTP 429). Espera 1 minuto antes de volver a analizar.");
            }

            if (!response.IsSuccessStatusCode)
            {
                throw new Exception($"Error del servidor ({(int)response.StatusCode}).");
            }

            return await response.Content.ReadAsStringAsync();
        }
    }
}

// Ported from dragosniamtu/WPF-Liquid-Glass-Effect (Aghajari iOS Liquid Glass algorithm)
// Compiled for WPF ShaderEffect (Pixel Shader 3.0) with fxc.exe /T ps_3_0 /E main.
// Features: rounded-box SDF, spherical lens curvature (1 - sqrt(1 - d^2)),
// per-channel RGB chromatic dispersion, dynamic Gaussian blur, borderless optical bevel.

sampler2D inputSampler : register(s0);

float AspectRatio         : register(c0); // width / height
float CornerRadiusNorm    : register(c1); // corner radius / height (e.g. 0.36)
float RefractionStrength  : register(c2); // 0..2 (default 1.0)
float ChromaticAberration : register(c3); // 0..2 (default 1.0)
float BlurRadius          : register(c4); // UV-space blur radius (default 0.008)
float Brightness          : register(c5); // default 1.08
float LightMode           : register(c6); // 0 = Dark, 1 = Light
float FlowBoost           : register(c7); // 0..1 velocity-coupled optical shimmer
float4 TintColor          : register(c8); // glass tint RGBA

float sdRoundedBox(float2 p, float2 halfSize, float r)
{
    float2 q = abs(p) - max(halfSize - r, 0.0);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}

float4 sampleGlassBlur(float2 uv, float2 radius)
{
    float4 c = tex2D(inputSampler, uv) * 0.250;
    c += tex2D(inputSampler, saturate(uv + float2( radius.x,  0.0))) * 0.125;
    c += tex2D(inputSampler, saturate(uv + float2(-radius.x,  0.0))) * 0.125;
    c += tex2D(inputSampler, saturate(uv + float2( 0.0,  radius.y))) * 0.125;
    c += tex2D(inputSampler, saturate(uv + float2( 0.0, -radius.y))) * 0.125;
    c += tex2D(inputSampler, saturate(uv + float2( radius.x,  radius.y) * 0.72)) * 0.0625;
    c += tex2D(inputSampler, saturate(uv + float2(-radius.x,  radius.y) * 0.72)) * 0.0625;
    c += tex2D(inputSampler, saturate(uv + float2( radius.x, -radius.y) * 0.72)) * 0.0625;
    c += tex2D(inputSampler, saturate(uv + float2(-radius.x, -radius.y) * 0.72)) * 0.0625;
    return c;
}

float4 main(float2 uv : TEXCOORD) : COLOR
{
    float aspect = max(AspectRatio, 1.0);
    float2 invAspect = float2(1.0 / aspect, 1.0);
    float2 halfSize = float2(aspect * 0.5, 0.5);
    float2 p = (uv - 0.5) * float2(aspect, 1.0);
    float r = clamp(CornerRadiusNorm, 0.05, 0.49);

    float d = sdRoundedBox(p, halfSize, r);
    float coverage = 1.0 - smoothstep(-0.022, 0.012, d);
    if (coverage <= 0.001)
        return float4(0.0, 0.0, 0.0, 0.0);

    // Spherical convex lens curvature from dragosniamtu/WPF-Liquid-Glass-Effect
    float invSdf = max(-d, 0.0);
    float distFromCenter = 1.0 - saturate(invSdf / 0.36);
    float curvature = max(1.0 - distFromCenter * distFromCenter, 0.0);
    float distortion = 1.0 - sqrt(curvature);

    float lenSq = dot(p, p);
    float2 dir = (lenSq > 0.00001) ? (p * rsqrt(lenSq)) : float2(0.0, 0.0);

    float2 lensOffset = dir * distortion * (0.055 * RefractionStrength) * invAspect;
    float2 refractedUv = saturate(uv - lensOffset);

    // Chromatic dispersion profile peaking in the curved optical bevel (no harsh white stroke)
    float chromProfile = smoothstep(0.0, 0.04, invSdf) * (1.0 - smoothstep(0.04, 0.34, invSdf));
    float2 cShift = dir * (0.0035 + chromProfile * 0.014) * ChromaticAberration * (1.0 + FlowBoost * 0.65) * invAspect;

    float2 dynBlur = (BlurRadius * (1.0 - distFromCenter * 0.42)) * invAspect;

    float4 sampleR = sampleGlassBlur(saturate(refractedUv - cShift), dynBlur);
    float4 sampleG = sampleGlassBlur(refractedUv, dynBlur);
    float4 sampleB = sampleGlassBlur(saturate(refractedUv + cShift), dynBlur);

    // Unpremultiply safely before optical tone mapping
    float srcAlpha = max(sampleG.a, 0.001);
    float3 refractedRgb = float3(sampleR.r, sampleG.g, sampleB.b) / srcAlpha;

    // Delicate internal spherical lens refraction matching Preview #2 (clear smoked glass, never bright/milky)
    float topCaustic = pow(saturate(1.0 - uv.y * 1.55), 2.1) * (0.075 + FlowBoost * 0.06);
    float bottomBounce = pow(saturate((uv.y - 0.58) / 0.42), 2.2) * (0.038 + FlowBoost * 0.03);

    // Prismatic RGB chromatic dispersion shimmer along curved bevel (dragosniamtu/WPF-Liquid-Glass-Effect signature)
    float bevelBand = chromProfile * ChromaticAberration * (0.11 + FlowBoost * 0.07);
    float3 prismShift = float3(
        saturate(dir.x * 0.55 - dir.y * 0.45 + 0.32),
        saturate(0.32 - abs(dir.x) * 0.22),
        saturate(-dir.x * 0.55 + dir.y * 0.45 + 0.36)
    ) * bevelBand;

    float3 glassRgb = refractedRgb * Brightness;
    glassRgb = lerp(glassRgb, TintColor.rgb, saturate(TintColor.a));

    if (LightMode > 0.5)
    {
        glassRgb += float3(topCaustic * 0.85, topCaustic * 0.88, topCaustic * 0.92);
        glassRgb += prismShift * 0.55;
        glassRgb -= float3(0.025, 0.025, 0.02) * (1.0 - curvature) * 0.40;
    }
    else
    {
        float darkCaustic = topCaustic + bottomBounce;
        glassRgb += float3(darkCaustic, darkCaustic, darkCaustic);
        glassRgb += prismShift * 0.95;
    }

    glassRgb = saturate(glassRgb);

    // Clear translucent optical body matching Preview #2 (zero harsh white outline)
    float outAlpha = saturate(lerp(srcAlpha, 0.92, TintColor.a * 0.35)) * coverage;
    return float4(glassRgb * outAlpha, outAlpha);
}

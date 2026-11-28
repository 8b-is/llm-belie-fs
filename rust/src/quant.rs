//! MLX-QUANT Quantization: mxfp4, mxfp8, nvfp4, affine
//!
//! ## Quantization Schemes
//! - **mxfp4**: 4-bit OCP MX FP4 (8 values/byte, shared 8-bit exponent)
//! - **mxfp8**: 8-bit OCP MX FP8 (1 value/byte, shared 8-bit exponent)
//! - **nvfp4**: NVIDIA FP4 (6-bit mantissa + 2-bit exponent)
//! - **affine**: Standard per-tensor/per-channel affine

use anyhow::Result;

/// Quantization scheme
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum QuantScheme {
    Mxfp4,
    Mxfp8,
    Nvfp4,
    Affine { bits: u8, symmetric: bool },
}

/// Quantization config
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct QuantConfig {
    pub scheme: QuantScheme,
    pub group_size: usize,
    pub axis: Option<usize>,
    pub use_mlx: bool,
}

impl Default for QuantConfig {
    fn default() -> Self {
        Self {
            scheme: QuantScheme::Mxfp4,
            group_size: 32,
            axis: None,
            use_mlx: true,
        }
    }
}

/// Quantized tensor
#[derive(Debug, Clone)]
pub struct QuantizedTensor {
    pub data: Vec<u8>,
    pub shape: Vec<usize>,
    pub scheme: QuantScheme,
    pub group_size: usize,
    pub scale: Option<Vec<f32>>,
    pub zero_point: Option<Vec<i32>>,
    pub exponent: Option<Vec<u8>>, // For MX formats
}

/// Quantize FP32 tensor
pub fn quantize(input: &[f32], config: &QuantConfig) -> Result<QuantizedTensor> {
    match config.scheme {
        QuantScheme::Mxfp4 => quantize_mxfp4(input, config.group_size),
        QuantScheme::Mxfp8 => quantize_mxfp8(input, config.group_size),
        QuantScheme::Nvfp4 => quantize_nvfp4(input, config.group_size),
        QuantScheme::Affine { bits, symmetric } => {
            quantize_affine(input, bits, symmetric, config.group_size)
        }
    }
}

/// Dequantize to FP32
pub fn dequantize(qt: &QuantizedTensor) -> Result<Vec<f32>> {
    match qt.scheme {
        QuantScheme::Mxfp4 => dequantize_mxfp4(qt),
        QuantScheme::Mxfp8 => dequantize_mxfp8(qt),
        QuantScheme::Nvfp4 => dequantize_nvfp4(qt),
        QuantScheme::Affine { bits, symmetric } => dequantize_affine(qt, bits, symmetric),
    }
}

/// MXFP4 quantization: 4-bit with shared exponent per group
/// 8 values per byte, shared 8-bit exponent (E4M3-like)
fn quantize_mxfp4(input: &[f32], group_size: usize) -> Result<QuantizedTensor> {
    let groups = input.len().div_ceil(group_size);
    let mut data = Vec::with_capacity(input.len() / 2);
    let mut exponents = Vec::with_capacity(groups);

    for g in 0..groups {
        let start = g * group_size;
        let end = (start + group_size).min(input.len());
        let group = &input[start..end];

        // Find max absolute value for shared exponent
        let max_abs = group.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let exp = if max_abs == 0.0 {
            0u8
        } else {
            // E4M3: 4-bit exponent (bias 8), 3-bit mantissa
            // Exponent range: -8 to +7 (with bias 8)

            (max_abs.log2().floor() as i32 + 8).clamp(0, 15) as u8
        };
        exponents.push(exp);

        // Quantize group to 4-bit
        let scale = 2.0f32.powi(exp as i32 - 8) / 7.0; // 4-bit signed: -8..7
        for chunk in group.chunks(2) {
            let v0 = chunk.first().copied().unwrap_or(0.0);
            let v1 = chunk.get(1).copied().unwrap_or(0.0);

            let q0 = ((v0 / scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;
            let q1 = ((v1 / scale).round().clamp(-8.0, 7.0) as i8 + 8) as u8;

            data.push((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }

    Ok(QuantizedTensor {
        data,
        shape: vec![input.len()],
        scheme: QuantScheme::Mxfp4,
        group_size,
        scale: None,
        zero_point: None,
        exponent: Some(exponents),
    })
}

/// MXFP4 dequantization
fn dequantize_mxfp4(qt: &QuantizedTensor) -> Result<Vec<f32>> {
    let mut output = Vec::with_capacity(qt.data.len() * 2);
    let exponents = qt
        .exponent
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Missing exponents"))?;

    for (g, &exp) in exponents.iter().enumerate() {
        let base = g * qt.group_size * 2 / 2; // 2 values per byte
        let scale = 2.0f32.powi(exp as i32 - 8) / 7.0;

        for &byte in &qt.data[base..(base + qt.group_size / 2).min(qt.data.len())] {
            let v0 = (byte & 0xF) as i8 - 8;
            let v1 = ((byte >> 4) & 0xF) as i8 - 8;
            output.push(v0 as f32 * scale);
            output.push(v1 as f32 * scale);
        }
    }
    output.truncate(qt.shape[0]);
    Ok(output)
}

/// MXFP8 quantization: 8-bit with shared exponent
fn quantize_mxfp8(input: &[f32], group_size: usize) -> Result<QuantizedTensor> {
    let groups = input.len().div_ceil(group_size);
    let mut data = Vec::with_capacity(input.len());
    let mut exponents = Vec::with_capacity(groups);

    for g in 0..groups {
        let start = g * group_size;
        let end = (start + group_size).min(input.len());
        let group = &input[start..end];

        let max_abs = group.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let exp = if max_abs == 0.0 {
            0u8
        } else {
            // E5M2: 5-bit exponent (bias 15), 2-bit mantissa

            (max_abs.log2().floor() as i32 + 15).clamp(0, 31) as u8
        };
        exponents.push(exp);

        let scale = 2.0f32.powi(exp as i32 - 15) / 3.0; // 2-bit mantissa: 0..3
        for &v in group {
            let q = ((v / scale).round().clamp(-4.0, 3.0) as i8 + 4) as u8;
            data.push(q & 0x1F); // 5 bits
        }
    }

    Ok(QuantizedTensor {
        data,
        shape: vec![input.len()],
        scheme: QuantScheme::Mxfp8,
        group_size,
        scale: None,
        zero_point: None,
        exponent: Some(exponents),
    })
}

fn dequantize_mxfp8(qt: &QuantizedTensor) -> Result<Vec<f32>> {
    let mut output = Vec::with_capacity(qt.data.len());
    let exponents = qt
        .exponent
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Missing exponents"))?;

    for (g, &exp) in exponents.iter().enumerate() {
        let base = g * qt.group_size;
        let scale = 2.0f32.powi(exp as i32 - 15) / 3.0;

        for &byte in &qt.data[base..(base + qt.group_size).min(qt.data.len())] {
            let v = (byte & 0x1F) as i8 - 4;
            output.push(v as f32 * scale);
        }
    }
    output.truncate(qt.shape[0]);
    Ok(output)
}

/// NVFP4: NVIDIA 4-bit format
fn quantize_nvfp4(input: &[f32], group_size: usize) -> Result<QuantizedTensor> {
    // NVFP4: 6-bit mantissa + 2-bit exponent per 2 values
    // Similar to MXFP4 but different exponent bias
    let groups = input.len().div_ceil(group_size);
    let mut data = Vec::with_capacity(input.len() / 2);
    let mut exponents = Vec::with_capacity(groups);

    for g in 0..groups {
        let start = g * group_size;
        let end = (start + group_size).min(input.len());
        let group = &input[start..end];

        let max_abs = group.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let exp = if max_abs == 0.0 {
            0u8
        } else {
            // NVFP4: 2-bit exponent (bias 1), 6-bit mantissa

            (max_abs.log2().floor() as i32 + 1).clamp(0, 3) as u8
        };
        exponents.push(exp);

        let scale = 2.0f32.powi(exp as i32 - 1) / 31.0; // 6-bit: 0..31 (or -32..31)
        for chunk in group.chunks(2) {
            let v0 = chunk.first().copied().unwrap_or(0.0);
            let v1 = chunk.get(1).copied().unwrap_or(0.0);

            let q0 = ((v0 / scale).round().clamp(-32.0, 31.0) as i8 + 32) as u8;
            let q1 = ((v1 / scale).round().clamp(-32.0, 31.0) as i8 + 32) as u8;

            // Pack: 6 bits each = 12 bits total, plus 2-bit shared exponent
            data.push(q0 & 0x3F);
            data.push(q1 & 0x3F);
        }
    }

    Ok(QuantizedTensor {
        data,
        shape: vec![input.len()],
        scheme: QuantScheme::Nvfp4,
        group_size,
        scale: None,
        zero_point: None,
        exponent: Some(exponents),
    })
}

fn dequantize_nvfp4(qt: &QuantizedTensor) -> Result<Vec<f32>> {
    let mut output = Vec::with_capacity(qt.data.len());
    let exponents = qt
        .exponent
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Missing exponents"))?;

    for (g, &exp) in exponents.iter().enumerate() {
        let base = g * qt.group_size;
        let scale = 2.0f32.powi(exp as i32 - 1) / 31.0;

        for i in 0..(qt.group_size / 2).min((qt.data.len() - base) / 2) {
            let v0 = qt.data[base + i * 2] as i8 - 32;
            let v1 = qt.data[base + i * 2 + 1] as i8 - 32;
            output.push(v0 as f32 * scale);
            output.push(v1 as f32 * scale);
        }
    }
    output.truncate(qt.shape[0]);
    Ok(output)
}

/// Affine quantization (standard)
fn quantize_affine(
    input: &[f32],
    bits: u8,
    symmetric: bool,
    group_size: usize,
) -> Result<QuantizedTensor> {
    let levels = (1u32 << bits) as f32;
    let groups = input.len().div_ceil(group_size);
    let mut data = Vec::with_capacity(input.len());
    let mut scales = Vec::with_capacity(groups);
    let mut zero_points = Vec::with_capacity(groups);

    for g in 0..groups {
        let start = g * group_size;
        let end = (start + group_size).min(input.len());
        let group = &input[start..end];

        let (min_v, max_v) = group
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), &v| {
                (mn.min(v), mx.max(v))
            });

        let (scale, zero_point) = if symmetric {
            let max_abs = max_v.abs().max(min_v.abs());
            let scale = if max_abs > 0.0 {
                max_abs / ((levels - 1.0) / 2.0)
            } else {
                1.0
            };
            (scale, 0)
        } else {
            let scale = if max_v > min_v {
                (max_v - min_v) / (levels - 1.0)
            } else {
                1.0
            };
            let zp = (-min_v / scale).round() as i32;
            (scale, zp.clamp(0, (levels - 1.0) as i32))
        };

        scales.push(scale);
        zero_points.push(zero_point);

        for &v in group {
            let q = ((v / scale).round() + zero_point as f32).clamp(0.0, levels - 1.0) as u32;
            // Pack based on bits
            match bits {
                4 => data.push(q as u8),
                8 => data.push(q as u8),
                _ => data.extend_from_slice(&q.to_le_bytes()[..(bits as usize / 8)]),
            }
        }
    }

    Ok(QuantizedTensor {
        data,
        shape: vec![input.len()],
        scheme: QuantScheme::Affine { bits, symmetric },
        group_size,
        scale: Some(scales),
        zero_point: Some(zero_points),
        exponent: None,
    })
}

fn dequantize_affine(qt: &QuantizedTensor, bits: u8, _symmetric: bool) -> Result<Vec<f32>> {
    let mut output = Vec::with_capacity(qt.shape[0]);
    let scales = qt
        .scale
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Missing scales"))?;
    let zps = qt
        .zero_point
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("Missing zero points"))?;

    let mut idx = 0;
    for g in 0..scales.len() {
        let scale = scales[g];
        let zp = zps[g];
        let group_end = ((g + 1) * qt.group_size).min(qt.shape[0]);

        for i in idx..group_end {
            let q = match bits {
                4 => qt.data[i] as u32,
                8 => qt.data[i] as u32,
                _ => u32::from_le_bytes([
                    qt.data[i * 4],
                    qt.data[i * 4 + 1],
                    qt.data[i * 4 + 2],
                    qt.data[i * 4 + 3],
                ]),
            };
            let v = (q as f32 - zp as f32) * scale;
            output.push(v);
        }
        idx = group_end;
    }
    Ok(output)
}

/// Quantized MatMul (INT8/FP4)
pub fn quantized_matmul(
    a: &QuantizedTensor,
    b: &QuantizedTensor,
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let a_f32 = dequantize(a)?;
    let b_f32 = dequantize(b)?;
    let mut c = vec![0.0f32; m * n];

    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for l in 0..k {
                sum += a_f32[i * k + l] * b_f32[l * n + j];
            }
            c[i * n + j] = sum;
        }
    }
    Ok(c)
}

//! Best-effort static shape inference for op helper outputs.
//!
//! ONNX requires main-graph outputs to carry a shape annotation (at least the rank), and a wrong
//! annotation makes `onnx.checker` / strict runtimes reject the model. These helpers compute the
//! output shape metadata from input metadata following the ONNX operator specs. Any dimension
//! that cannot be determined statically becomes [`Dim::Unknown`]; if even the rank is unknown,
//! the result is [`Shape::unknown`].

use crate::{Dim, Shape};

/// Returns the dims if the rank is known.
pub(crate) fn known(shape: &Shape) -> Option<&[Dim]> {
    shape.dims()
}

fn norm_axis(axis: i64, rank: usize) -> Option<usize> {
    let rank = rank as i64;
    let axis = if axis < 0 { axis + rank } else { axis };
    (0..rank).contains(&axis).then_some(axis as usize)
}

fn product(dims: &[Dim]) -> Dim {
    dims.iter()
        .try_fold(1i64, |acc, dim| match dim {
            Dim::Fixed(n) => Some(acc * n),
            _ => None,
        })
        .map_or(Dim::Unknown, Dim::Fixed)
}

/// ONNX multidirectional (numpy-style) broadcasting.
pub(crate) fn broadcast(lhs: &[Dim], rhs: &[Dim]) -> Shape {
    let rank = lhs.len().max(rhs.len());
    let at = |dims: &[Dim], i: usize| -> Dim {
        // Right-aligned; missing leading dims behave like 1.
        let offset = rank - dims.len();
        if i < offset {
            Dim::Fixed(1)
        } else {
            dims[i - offset].clone()
        }
    };
    Shape::from_dims(
        (0..rank)
            .map(|i| match (at(lhs, i), at(rhs, i)) {
                (Dim::Fixed(1), other) | (other, Dim::Fixed(1)) => other,
                (a, b) if a == b => a,
                // A concrete non-1 size wins over a symbol/unknown that must broadcast to it.
                (Dim::Fixed(n), _) | (_, Dim::Fixed(n)) => Dim::Fixed(n),
                _ => Dim::Unknown,
            })
            .collect::<Vec<_>>(),
    )
}

/// `MatMul` (numpy `matmul` semantics).
pub(crate) fn matmul(lhs: &[Dim], rhs: &[Dim]) -> Shape {
    match (lhs.len(), rhs.len()) {
        (0, _) | (_, 0) => Shape::unknown(), // MatMul inputs must have rank >= 1
        (1, 1) => Shape::scalar(),
        (1, _) => {
            let mut dims = rhs.to_vec();
            dims.remove(dims.len() - 2);
            Shape::from_dims(dims)
        }
        (_, 1) => Shape::from_dims(lhs[..lhs.len() - 1].to_vec()),
        (l, r) => {
            let mut dims = broadcast(&lhs[..l - 2], &rhs[..r - 2])
                .into_dims()
                .unwrap_or_default();
            dims.push(lhs[l - 2].clone());
            dims.push(rhs[r - 1].clone());
            Shape::from_dims(dims)
        }
    }
}

/// `Transpose`; an empty `perm` reverses the axes.
pub(crate) fn transpose(input: &Shape, perm: &[i64]) -> Shape {
    let Some(dims) = known(input) else {
        return Shape::unknown();
    };
    if perm.is_empty() {
        return Shape::from_dims(dims.iter().rev().cloned().collect::<Vec<_>>());
    }
    if perm.len() != dims.len() {
        return Shape::unknown();
    }
    Shape::from_dims(
        perm.iter()
            .map(|&p| {
                norm_axis(p, dims.len())
                    .map(|p| dims[p].clone())
                    .unwrap_or(Dim::Unknown)
            })
            .collect::<Vec<_>>(),
    )
}

/// `Flatten`: always rank 2.
pub(crate) fn flatten(input: &Shape, axis: i64) -> Shape {
    match known(input) {
        Some(dims) => {
            let rank = dims.len() as i64;
            let axis = if axis < 0 { axis + rank } else { axis }.clamp(0, rank) as usize;
            Shape::from_dims([product(&dims[..axis]), product(&dims[axis..])])
        }
        None => Shape::from_dims([Dim::Unknown, Dim::Unknown]),
    }
}

/// `Reshape` with a statically known target (supports `0` = copy and `-1` = infer).
pub(crate) fn reshape(input: &Shape, target: &[i64]) -> Shape {
    let mut dims = target
        .iter()
        .enumerate()
        .map(|(i, &d)| match d {
            d if d > 0 => Dim::Fixed(d),
            0 => input.dim(i as i64).cloned().unwrap_or(Dim::Unknown),
            _ => Dim::Unknown,
        })
        .collect::<Vec<_>>();
    // Resolve a single -1 when every other size is known.
    if let (Some(minus_one), Dim::Fixed(total)) = (
        target.iter().position(|&d| d == -1),
        known(input).map_or(Dim::Unknown, product),
    ) {
        let rest = dims
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != minus_one)
            .map(|(_, d)| d.clone())
            .collect::<Vec<_>>();
        if let Dim::Fixed(rest) = product(&rest) {
            if rest > 0 && total % rest == 0 {
                dims[minus_one] = Dim::Fixed(total / rest);
            }
        }
    }
    Shape::from_dims(dims)
}

/// `Slice` with static parameters.
pub(crate) fn slice(
    input: &Shape,
    starts: &[i64],
    ends: &[i64],
    axes: Option<&[i64]>,
    steps: Option<&[i64]>,
) -> Shape {
    let Some(dims) = known(input) else {
        return Shape::unknown();
    };
    let mut out = dims.to_vec();
    for i in 0..starts.len().min(ends.len()) {
        let axis = axes.map_or(Some(i), |axes| {
            axes.get(i).and_then(|&a| norm_axis(a, dims.len()))
        });
        let Some(axis) = axis else {
            return Shape::from_dims(vec![Dim::Unknown; dims.len()]);
        };
        let step = steps.and_then(|s| s.get(i)).copied().unwrap_or(1);
        out[axis] = match (&dims[axis], step) {
            (_, 0) => Dim::Unknown,
            (Dim::Fixed(d), step) => {
                let d = *d;
                let fix = |v: i64| if v < 0 { v.saturating_add(d) } else { v };
                let (s, e) = (fix(starts[i]), fix(ends[i]));
                let len = if step > 0 {
                    let (s, e) = (s.clamp(0, d), e.clamp(0, d));
                    (e - s + step - 1).div_euclid(step)
                } else {
                    let (s, e) = (s.clamp(0, d - 1), e.clamp(-1, d - 1));
                    (s - e - step - 1).div_euclid(-step)
                };
                Dim::Fixed(len.max(0))
            }
            _ => Dim::Unknown,
        };
    }
    Shape::from_dims(out)
}

/// `Concat`.
pub(crate) fn concat(inputs: &[&Shape], axis: i64) -> Shape {
    let Some(first) = inputs.iter().find_map(|s| known(s)) else {
        return Shape::unknown();
    };
    let Some(axis) = norm_axis(axis, first.len()) else {
        return Shape::unknown();
    };
    let mut out = first.to_vec();
    out[axis] = inputs
        .iter()
        .map(|s| known(s).and_then(|d| d.get(axis)).cloned())
        .try_fold(0i64, |acc, d| match d {
            Some(Dim::Fixed(n)) => Some(acc + n),
            _ => None,
        })
        .map_or(Dim::Unknown, Dim::Fixed);
    Shape::from_dims(out)
}

/// `Squeeze`; `None` axes squeezes every static 1.
pub(crate) fn squeeze(input: &Shape, axes: Option<&[i64]>) -> Shape {
    let Some(dims) = known(input) else {
        return Shape::unknown();
    };
    match axes {
        Some(axes) => {
            let axes = axes
                .iter()
                .filter_map(|&a| norm_axis(a, dims.len()))
                .collect::<Vec<_>>();
            Shape::from_dims(
                dims.iter()
                    .enumerate()
                    .filter(|(i, _)| !axes.contains(i))
                    .map(|(_, d)| d.clone())
                    .collect::<Vec<_>>(),
            )
        }
        None if dims.iter().all(|d| matches!(d, Dim::Fixed(_))) => Shape::from_dims(
            dims.iter()
                .filter(|d| **d != Dim::Fixed(1))
                .cloned()
                .collect::<Vec<_>>(),
        ),
        None => Shape::unknown(),
    }
}

/// `Unsqueeze`.
pub(crate) fn unsqueeze(input: &Shape, axes: &[i64]) -> Shape {
    let Some(dims) = known(input) else {
        return Shape::unknown();
    };
    let out_rank = dims.len() + axes.len();
    let mut axes = axes
        .iter()
        .filter_map(|&a| norm_axis(a, out_rank))
        .collect::<Vec<_>>();
    axes.sort_unstable();
    let mut rest = dims.iter();
    Shape::from_dims(
        (0..out_rank)
            .map(|i| {
                if axes.contains(&i) {
                    Dim::Fixed(1)
                } else {
                    rest.next().cloned().unwrap_or(Dim::Unknown)
                }
            })
            .collect::<Vec<_>>(),
    )
}

/// `ReduceSum`/`ReduceMean`; `None` axes reduces over every axis.
pub(crate) fn reduce(input: &Shape, axes: Option<&[i64]>, keepdims: bool) -> Shape {
    let Some(dims) = known(input) else {
        return Shape::unknown();
    };
    // Empty axes with the default `noop_with_empty_axes = 0` also reduce over every axis.
    let axes = match axes.filter(|axes| !axes.is_empty()) {
        Some(axes) => axes
            .iter()
            .filter_map(|&a| norm_axis(a, dims.len()))
            .collect::<Vec<_>>(),
        None => (0..dims.len()).collect(),
    };
    Shape::from_dims(
        dims.iter()
            .enumerate()
            .filter_map(|(i, d)| match (axes.contains(&i), keepdims) {
                (false, _) => Some(d.clone()),
                (true, true) => Some(Dim::Fixed(1)),
                (true, false) => None,
            })
            .collect::<Vec<_>>(),
    )
}

/// `Gather`: `data[..axis] ++ indices ++ data[axis + 1..]`.
pub(crate) fn gather(data: Option<&[Dim]>, indices: Option<&[Dim]>, axis: i64) -> Shape {
    let (Some(data), Some(indices)) = (data, indices) else {
        return Shape::unknown();
    };
    let Some(axis) = norm_axis(axis, data.len()) else {
        return Shape::unknown();
    };
    let mut out = data[..axis].to_vec();
    out.extend_from_slice(indices);
    out.extend_from_slice(&data[axis + 1..]);
    Shape::from_dims(out)
}

/// 1D `Conv` with weight `[out_channels, in_channels / groups, kernel]`.
pub(crate) fn conv1d(
    input: &Shape,
    weight: &[i64],
    pads: [i64; 2],
    stride: i64,
    dilation: i64,
) -> Shape {
    let (batch, length) = match known(input) {
        Some([n, _, l]) => (n.clone(), l.clone()),
        _ => (Dim::Unknown, Dim::Unknown),
    };
    let out_channels = weight.first().copied().map_or(Dim::Unknown, Dim::Fixed);
    let out_length = match (length, weight.get(2)) {
        (Dim::Fixed(l), Some(&k)) if stride > 0 => {
            Dim::Fixed((l + pads[0] + pads[1] - dilation * (k - 1) - 1).div_euclid(stride) + 1)
        }
        _ => Dim::Unknown,
    };
    Shape::from_dims([batch, out_channels, out_length])
}

/// N-d sliding window (`Conv`, `MaxPool`, `AveragePool` with floor rounding) over
/// `[batch, channels, *spatial]`. `pads` uses the ONNX layout `[begin_0.., end_0..]`.
/// `channels` overrides the channel dim (conv: weight out-channels; pooling: `None` keeps it).
pub(crate) fn sliding_window(
    input: &Shape,
    channels: Option<Dim>,
    kernel: &[i64],
    pads: &[i64],
    strides: &[i64],
    dilations: &[i64],
) -> Shape {
    let n = kernel.len();
    let Some(dims) = known(input).filter(|dims| dims.len() == n + 2) else {
        let mut out = vec![Dim::Unknown; n + 2];
        if let Some(c) = channels {
            out[1] = c;
        }
        return Shape::from_dims(out);
    };
    let mut out = vec![dims[0].clone(), channels.unwrap_or_else(|| dims[1].clone())];
    for i in 0..n {
        out.push(match &dims[i + 2] {
            Dim::Fixed(len) if strides[i] > 0 => {
                let span = dilations[i] * (kernel[i] - 1) + 1;
                Dim::Fixed((len + pads[i] + pads[i + n] - span).div_euclid(strides[i]) + 1)
            }
            _ => Dim::Unknown,
        });
    }
    Shape::from_dims(out)
}

/// `ConvTranspose` output dims over `[batch, channels, *spatial]` (explicit pads, no
/// `output_shape`/`auto_pad`). `pads` uses the ONNX layout `[begin_0.., end_0..]`.
pub(crate) fn conv_transpose(
    input: &Shape,
    channels: Dim,
    kernel: &[i64],
    pads: &[i64],
    strides: &[i64],
    dilations: &[i64],
    output_padding: &[i64],
) -> Shape {
    let n = kernel.len();
    let Some(dims) = known(input).filter(|dims| dims.len() == n + 2) else {
        let mut out = vec![Dim::Unknown; n + 2];
        out[1] = channels;
        return Shape::from_dims(out);
    };
    let mut out = vec![dims[0].clone(), channels];
    for i in 0..n {
        out.push(match &dims[i + 2] {
            Dim::Fixed(len) => Dim::Fixed(
                strides[i] * (len - 1) + output_padding[i] + dilations[i] * (kernel[i] - 1) + 1
                    - pads[i]
                    - pads[i + n],
            ),
            _ => Dim::Unknown,
        });
    }
    Shape::from_dims(out)
}

/// `Attention` (opset 24): `[b, s_q, q_heads * v_head_dim]` for 3D inputs,
/// `[b, q_heads, s_q, v_head_dim]` for 4D inputs.
pub(crate) fn attention(q: &Shape, v: &Shape, q_heads: i64, kv_heads: i64) -> Shape {
    match (q.dims().unwrap_or_default(), v.dims().unwrap_or_default()) {
        ([b, s, _], [_, _, v_hidden]) => {
            let hidden = match v_hidden {
                Dim::Fixed(n) => Dim::Fixed(n / kv_heads * q_heads),
                _ => Dim::Unknown,
            };
            Shape::from_dims([b.clone(), s.clone(), hidden])
        }
        ([b, h, s, _], [_, _, _, dv]) => {
            Shape::from_dims([b.clone(), h.clone(), s.clone(), dv.clone()])
        }
        ([b, s, _], _) => Shape::from_dims([b.clone(), s.clone(), Dim::Unknown]),
        ([b, h, s, _], _) => Shape::from_dims([b.clone(), h.clone(), s.clone(), Dim::Unknown]),
        _ => Shape::unknown(),
    }
}

/// `LSTM` output `Y` (layout 0): `[seq, num_directions, batch, hidden]`.
pub(crate) fn lstm_y(input: &Shape, num_directions: i64, hidden: i64) -> Shape {
    let (seq, batch) = match known(input) {
        Some([s, b, _]) => (s.clone(), b.clone()),
        _ => (Dim::Unknown, Dim::Unknown),
    };
    Shape::from_dims([seq, Dim::Fixed(num_directions), batch, Dim::Fixed(hidden)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(dims: &[i64]) -> Shape {
        Shape::from_dims(dims.iter().copied().map(Dim::Fixed).collect::<Vec<_>>())
    }

    #[test]
    fn slice_matches_numpy() {
        let x = s(&[10]);
        let cases: [(i64, i64, i64, i64); 7] = [
            (1, -1, 1, 8),
            (0, i64::MAX, 2, 5),
            (-3, i64::MAX, 1, 3),
            (i64::MAX, i64::MIN, -1, 10),
            (8, 2, -2, 3),
            (5, 2, 1, 0),
            (-100, 100, 3, 4),
        ];
        for (start, end, step, want) in cases {
            assert_eq!(
                slice(&x, &[start], &[end], None, Some(&[step])),
                s(&[want]),
                "{start}:{end}:{step}"
            );
        }
    }

    #[test]
    fn reshape_resolves_minus_one() {
        assert_eq!(reshape(&s(&[2, 3, 4]), &[0, -1]), s(&[2, 12]));
        let sym = Shape::from_dims([Dim::from("b"), Dim::Fixed(4)]);
        assert_eq!(
            reshape(&sym, &[0, -1, 2]),
            Shape::from_dims([Dim::from("b"), Dim::Unknown, Dim::Fixed(2)])
        );
    }

    #[test]
    fn broadcast_and_matmul() {
        let b = Shape::from_dims([Dim::from("batch"), Dim::Fixed(1), Dim::Fixed(4)]);
        assert_eq!(
            broadcast(b.dims().unwrap(), &[Dim::Fixed(3), Dim::Fixed(4)]),
            Shape::from_dims([Dim::from("batch"), Dim::Fixed(3), Dim::Fixed(4)])
        );
        assert_eq!(
            matmul(s(&[2, 3, 4]).dims().unwrap(), s(&[4, 5]).dims().unwrap()),
            s(&[2, 3, 5])
        );
        assert_eq!(
            matmul(s(&[4]).dims().unwrap(), s(&[2, 4, 5]).dims().unwrap()),
            s(&[2, 5])
        );
    }

    #[test]
    fn unsqueeze_squeeze_reduce_gather() {
        assert_eq!(unsqueeze(&s(&[2, 3]), &[0, -1]), s(&[1, 2, 3, 1]));
        assert_eq!(squeeze(&s(&[1, 2, 1]), None), s(&[2]));
        assert_eq!(squeeze(&s(&[1, 2, 1]), Some(&[-1])), s(&[1, 2]));
        assert_eq!(reduce(&s(&[2, 3, 4]), Some(&[0, -1]), false), s(&[3]));
        assert_eq!(reduce(&s(&[2, 3, 4]), None, true), s(&[1, 1, 1]));
        // Rank-0 results are scalars, not unknown-rank shapes.
        assert_eq!(reduce(&s(&[2, 3]), None, false), Shape::scalar());
        assert_eq!(squeeze(&s(&[1]), None), Shape::scalar());
        assert_eq!(
            gather(Some(&[Dim::Fixed(5)]), Some(&[]), 0),
            Shape::scalar()
        );
        assert_eq!(matmul(&[Dim::Fixed(4)], &[Dim::Fixed(4)]), Shape::scalar());
        assert_eq!(reduce(&Shape::unknown(), None, false), Shape::unknown());
        assert_eq!(
            gather(
                Some(s(&[10, 4]).dims().unwrap()),
                Some(s(&[2, 3]).dims().unwrap()),
                0
            ),
            s(&[2, 3, 4])
        );
        assert_eq!(
            conv1d(&s(&[2, 4, 11]), &[6, 2, 3], [2, 2], 1, 2),
            s(&[2, 6, 11])
        );
        assert_eq!(
            conv1d(&s(&[2, 4, 11]), &[6, 4, 3], [1, 1], 2, 1),
            s(&[2, 6, 6])
        );
    }
}

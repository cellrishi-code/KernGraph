use kerngraph_core::{MemoryReport, NodeId, PropertyValue};
use kerngraph_query::{
    Aggregation, CompareOp, FieldRef, Predicate, QueryResult, QuerySpec, QueryTarget, QueryValue,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

pub fn py_to_node_id(id: i64) -> PyResult<NodeId> {
    if id < 0 {
        return Err(PyValueError::new_err(format!(
            "node id must be non-negative, got {id}"
        )));
    }
    NodeId::try_from_usize(id as usize).map_err(crate::errors::graph_err_to_py)
}

pub fn py_to_property_value(obj: &Bound<'_, PyAny>) -> PyResult<PropertyValue> {
    if obj.is_instance_of::<PyBool>() {
        Ok(PropertyValue::Bool(obj.extract::<bool>()?))
    } else if obj.is_instance_of::<PyInt>() {
        Ok(PropertyValue::Int(obj.extract::<i64>()?))
    } else if obj.is_instance_of::<PyFloat>() {
        Ok(PropertyValue::Float(obj.extract::<f64>()?))
    } else if obj.is_instance_of::<PyString>() {
        Ok(PropertyValue::Str(obj.extract::<String>()?))
    } else {
        Err(PyValueError::new_err(
            "typed property value must be int, float, bool, or str",
        ))
    }
}

pub fn property_value_to_py(py: Python<'_>, val: PropertyValue) -> PyResult<Py<PyAny>> {
    Ok(match val {
        PropertyValue::Int(x) => x.into_pyobject(py)?.into_any().unbind(),
        PropertyValue::Float(x) => x.into_pyobject(py)?.into_any().unbind(),
        PropertyValue::Bool(b) => PyBool::new(py, b).to_owned().into_any().unbind(),
        PropertyValue::Str(s) => PyString::new(py, &s).into_any().unbind(),
    })
}

pub fn query_value_to_py(py: Python<'_>, val: QueryValue) -> PyResult<Py<PyAny>> {
    Ok(match val {
        QueryValue::Null => py.None(),
        QueryValue::Int(x) => x.into_pyobject(py)?.into_any().unbind(),
        QueryValue::Float(x) => x.into_pyobject(py)?.into_any().unbind(),
        QueryValue::Bool(b) => PyBool::new(py, b).to_owned().into_any().unbind(),
        QueryValue::Str(s) => PyString::new(py, &s).into_any().unbind(),
        QueryValue::List(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(query_value_to_py(py, item)?)?;
            }
            list.into_any().unbind()
        }
    })
}

pub fn py_to_query_value(obj: &Bound<'_, PyAny>) -> PyResult<QueryValue> {
    if obj.is_none() {
        Ok(QueryValue::Null)
    } else if obj.is_instance_of::<PyBool>() {
        Ok(QueryValue::Bool(obj.extract::<bool>()?))
    } else if obj.is_instance_of::<PyInt>() {
        Ok(QueryValue::Int(obj.extract::<i64>()?))
    } else if obj.is_instance_of::<PyFloat>() {
        Ok(QueryValue::Float(obj.extract::<f64>()?))
    } else if obj.is_instance_of::<PyString>() {
        Ok(QueryValue::Str(obj.extract::<String>()?))
    } else if let Ok(seq) = obj.extract::<Vec<Bound<'_, PyAny>>>() {
        let mut out = Vec::with_capacity(seq.len());
        for item in seq {
            out.push(py_to_query_value(&item)?);
        }
        Ok(QueryValue::List(out))
    } else {
        Err(PyValueError::new_err("unsupported query literal value"))
    }
}

pub fn parse_field_ref(name: &str) -> FieldRef {
    match name {
        "id" => FieldRef::Id,
        "degree" => FieldRef::Degree,
        "in_degree" => FieldRef::InDegree,
        "out_degree" => FieldRef::OutDegree,
        "component" => FieldRef::Component,
        "source" => FieldRef::Source,
        "target" => FieldRef::Target,
        "weight" => FieldRef::Weight,
        "hop" => FieldRef::Hop,
        other => FieldRef::Property(other.to_string()),
    }
}

pub fn parse_compare_op(op: &str) -> PyResult<CompareOp> {
    match op {
        "eq" | "==" => Ok(CompareOp::Eq),
        "ne" | "!=" => Ok(CompareOp::Ne),
        "gt" | ">" => Ok(CompareOp::Gt),
        "gte" | ">=" => Ok(CompareOp::Gte),
        "lt" | "<" => Ok(CompareOp::Lt),
        "lte" | "<=" => Ok(CompareOp::Lte),
        "in" => Ok(CompareOp::In),
        _ => Err(PyValueError::new_err(format!(
            "unsupported comparison operator '{op}'"
        ))),
    }
}

pub fn memory_report_to_dict(py: Python<'_>, rep: &MemoryReport) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("representation", &rep.representation)?;
    d.set_item("num_nodes", rep.num_nodes)?;
    d.set_item("num_edges", rep.num_edges)?;
    d.set_item("node_storage_bytes", rep.node_storage_bytes)?;
    d.set_item("edge_topology_bytes", rep.edge_topology_bytes)?;
    d.set_item("edge_properties_bytes", rep.edge_properties_bytes)?;
    d.set_item("node_attributes_bytes", rep.node_attributes_bytes)?;
    d.set_item("workspace_bytes", rep.workspace_bytes)?;
    d.set_item("total_allocated_bytes", rep.total_allocated_bytes)?;
    d.set_item("bytes_per_node", rep.bytes_per_node())?;
    d.set_item("bytes_per_edge", rep.bytes_per_edge())?;
    Ok(d.unbind())
}

/// Extracts edges `(u, v)` or `(u, v, weight)` efficiently from Python iterables or 2D buffers.
pub enum ExtractedEdges {
    Unweighted(Vec<(NodeId, NodeId)>),
    Weighted(Vec<(NodeId, NodeId, f64)>),
}

pub fn extract_edges(
    py: Python<'_>,
    edges_obj: &Bound<'_, PyAny>,
    weights_obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<ExtractedEdges> {
    let ext_weights: Option<Vec<f64>> = if let Some(w_any) = weights_obj {
        if let Ok(wbuf) = PyBuffer::<f64>::get(w_any) {
            if wbuf.dimensions() == 1 && wbuf.is_c_contiguous() {
                Some(wbuf.to_vec(py)?)
            } else {
                Some(w_any.extract::<Vec<f64>>()?)
            }
        } else {
            Some(w_any.extract::<Vec<f64>>()?)
        }
    } else {
        None
    };

    // Fast path: 2D contiguous C-order buffer (e.g., NumPy int64/uint32/int32/float64 array)
    if let Ok(buf) = PyBuffer::<i64>::get(edges_obj) {
        if buf.dimensions() == 2 && buf.is_c_contiguous() {
            let shape = buf.shape();
            let rows = shape[0];
            let cols = shape[1];
            if cols == 2 || cols == 3 {
                let data = buf.to_vec(py)?;
                if cols == 2 {
                    if let Some(ref ws) = ext_weights {
                        if ws.len() != rows {
                            return Err(PyValueError::new_err("weights length must match edges count"));
                        }
                        let mut out = Vec::with_capacity(rows);
                        for r in 0..rows {
                            let u = py_to_node_id(data[r * 2])?;
                            let v = py_to_node_id(data[r * 2 + 1])?;
                            out.push((u, v, ws[r]));
                        }
                        return Ok(ExtractedEdges::Weighted(out));
                    }
                    let mut out = Vec::with_capacity(rows);
                    for r in 0..rows {
                        let u = py_to_node_id(data[r * 2])?;
                        let v = py_to_node_id(data[r * 2 + 1])?;
                        out.push((u, v));
                    }
                    return Ok(ExtractedEdges::Unweighted(out));
                } else {
                    let mut out = Vec::with_capacity(rows);
                    for r in 0..rows {
                        let u = py_to_node_id(data[r * 3])?;
                        let v = py_to_node_id(data[r * 3 + 1])?;
                        let w = data[r * 3 + 2] as f64;
                        out.push((u, v, w));
                    }
                    return Ok(ExtractedEdges::Weighted(out));
                }
            }
        }
    }
    if let Ok(buf) = PyBuffer::<u32>::get(edges_obj) {
        if buf.dimensions() == 2 && buf.is_c_contiguous() {
            let shape = buf.shape();
            let rows = shape[0];
            let cols = shape[1];
            if cols == 2 {
                let data = buf.to_vec(py)?;
                if let Some(ref ws) = ext_weights {
                    if ws.len() != rows {
                        return Err(PyValueError::new_err("weights length must match edges count"));
                    }
                    let mut out = Vec::with_capacity(rows);
                    for r in 0..rows {
                        let u = NodeId::try_from_usize(data[r * 2] as usize)
                            .map_err(crate::errors::graph_err_to_py)?;
                        let v = NodeId::try_from_usize(data[r * 2 + 1] as usize)
                            .map_err(crate::errors::graph_err_to_py)?;
                        out.push((u, v, ws[r]));
                    }
                    return Ok(ExtractedEdges::Weighted(out));
                }
                let mut out = Vec::with_capacity(rows);
                for r in 0..rows {
                    let u = NodeId::try_from_usize(data[r * 2] as usize)
                        .map_err(crate::errors::graph_err_to_py)?;
                    let v = NodeId::try_from_usize(data[r * 2 + 1] as usize)
                        .map_err(crate::errors::graph_err_to_py)?;
                    out.push((u, v));
                }
                return Ok(ExtractedEdges::Unweighted(out));
            }
        }
    }
    if let Ok(buf) = PyBuffer::<i32>::get(edges_obj) {
        if buf.dimensions() == 2 && buf.is_c_contiguous() {
            let shape = buf.shape();
            let rows = shape[0];
            let cols = shape[1];
            if cols == 2 {
                let data = buf.to_vec(py)?;
                if let Some(ref ws) = ext_weights {
                    if ws.len() != rows {
                        return Err(PyValueError::new_err("weights length must match edges count"));
                    }
                    let mut out = Vec::with_capacity(rows);
                    for r in 0..rows {
                        let u = py_to_node_id(data[r * 2] as i64)?;
                        let v = py_to_node_id(data[r * 2 + 1] as i64)?;
                        out.push((u, v, ws[r]));
                    }
                    return Ok(ExtractedEdges::Weighted(out));
                }
                let mut out = Vec::with_capacity(rows);
                for r in 0..rows {
                    let u = py_to_node_id(data[r * 2] as i64)?;
                    let v = py_to_node_id(data[r * 2 + 1] as i64)?;
                    out.push((u, v));
                }
                return Ok(ExtractedEdges::Unweighted(out));
            }
        }
    }
    if let Ok(buf) = PyBuffer::<f64>::get(edges_obj) {
        if buf.dimensions() == 2 && buf.is_c_contiguous() {
            let shape = buf.shape();
            let rows = shape[0];
            let cols = shape[1];
            if cols == 3 {
                let data = buf.to_vec(py)?;
                let mut out = Vec::with_capacity(rows);
                for r in 0..rows {
                    let u = py_to_node_id(data[r * 3] as i64)?;
                    let v = py_to_node_id(data[r * 3 + 1] as i64)?;
                    out.push((u, v, data[r * 3 + 2]));
                }
                return Ok(ExtractedEdges::Weighted(out));
            }
        }
    }

    // General Python iterable path
    let iter = edges_obj.try_iter()?;
    let (hint, _) = iter.size_hint();
    let mut unweighted = Vec::with_capacity(hint);
    let mut weighted: Option<Vec<(NodeId, NodeId, f64)>> = None;

    for item_res in iter {
        let item = item_res?;
        if let Ok(tup) = item.cast::<PyTuple>() {
            let len = tup.len();
            if len == 2 {
                let u = py_to_node_id(tup.get_item(0)?.extract::<i64>()?)?;
                let v = py_to_node_id(tup.get_item(1)?.extract::<i64>()?)?;
                if let Some(ref mut wvec) = weighted {
                    wvec.push((u, v, 1.0));
                } else {
                    unweighted.push((u, v));
                }
            } else if len == 3 {
                let u = py_to_node_id(tup.get_item(0)?.extract::<i64>()?)?;
                let v = py_to_node_id(tup.get_item(1)?.extract::<i64>()?)?;
                let w = tup.get_item(2)?.extract::<f64>()?;
                if weighted.is_none() {
                    let wvec: Vec<(NodeId, NodeId, f64)> =
                        unweighted.drain(..).map(|(a, b)| (a, b, 1.0)).collect();
                    weighted = Some(wvec);
                }
                if let Some(ref mut wvec) = weighted {
                    wvec.push((u, v, w));
                }
            } else {
                return Err(PyValueError::new_err(
                    "edge tuples must have length 2 (u, v) or 3 (u, v, weight)",
                ));
            }
        } else {
            let seq: Vec<Bound<'_, PyAny>> = item.extract()?;
            if seq.len() == 2 {
                let u = py_to_node_id(seq[0].extract::<i64>()?)?;
                let v = py_to_node_id(seq[1].extract::<i64>()?)?;
                if let Some(ref mut wvec) = weighted {
                    wvec.push((u, v, 1.0));
                } else {
                    unweighted.push((u, v));
                }
            } else if seq.len() == 3 {
                let u = py_to_node_id(seq[0].extract::<i64>()?)?;
                let v = py_to_node_id(seq[1].extract::<i64>()?)?;
                let w = seq[2].extract::<f64>()?;
                if weighted.is_none() {
                    let wvec: Vec<(NodeId, NodeId, f64)> =
                        unweighted.drain(..).map(|(a, b)| (a, b, 1.0)).collect();
                    weighted = Some(wvec);
                }
                if let Some(ref mut wvec) = weighted {
                    wvec.push((u, v, w));
                }
            } else {
                return Err(PyValueError::new_err(
                    "edge entries must be (u, v) or (u, v, weight)",
                ));
            }
        }
    }

    if let Some(ws) = ext_weights {
        if let Some(wvec) = weighted {
            return Ok(ExtractedEdges::Weighted(wvec));
        }
        if ws.len() != unweighted.len() {
            return Err(PyValueError::new_err("weights length must match edges count"));
        }
        let combined = unweighted
            .into_iter()
            .zip(ws)
            .map(|((u, v), w)| (u, v, w))
            .collect();
        return Ok(ExtractedEdges::Weighted(combined));
    }

    match weighted {
        Some(wvec) => Ok(ExtractedEdges::Weighted(wvec)),
        None => Ok(ExtractedEdges::Unweighted(unweighted)),
    }
}

fn slice_to_py_bytearray<T>(py: Python<'_>, vals: &[T], to_le: impl Fn(&T) -> Vec<u8>) -> Py<pyo3::types::PyByteArray> {
    #[cfg(target_endian = "little")]
    {
        let _ = to_le;
        let byte_len = std::mem::size_of_val(vals);
        // SAFETY: `T` is a plain little-endian numeric scalar (`f64`/`u32`/`u64`) and `byte_len`
        // matches `vals.len() * size_of::<T>()`. `PyByteArray::new` copies once into a writable
        // Python buffer so `np.frombuffer` needs no second copy.
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, byte_len) };
        pyo3::types::PyByteArray::new(py, bytes).unbind()
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut raw = Vec::with_capacity(std::mem::size_of_val(vals));
        for item in vals {
            raw.extend_from_slice(&to_le(item));
        }
        pyo3::types::PyByteArray::new(py, &raw).unbind()
    }
}

pub fn f64_vec_to_py_bytes(py: Python<'_>, vals: &[f64]) -> Py<pyo3::types::PyByteArray> {
    slice_to_py_bytearray(py, vals, |x| x.to_le_bytes().to_vec())
}

pub fn u32_vec_to_py_bytes(py: Python<'_>, vals: &[u32]) -> Py<pyo3::types::PyByteArray> {
    slice_to_py_bytearray(py, vals, |x| x.to_le_bytes().to_vec())
}

pub fn u64_vec_to_py_bytes(py: Python<'_>, vals: &[u64]) -> Py<pyo3::types::PyByteArray> {
    slice_to_py_bytearray(py, vals, |x| x.to_le_bytes().to_vec())
}

/// Builds a `QuerySpec` from Python arguments passed by `python/kerngraph/query.py`.
pub fn build_query_spec_from_py(
    target: &str,
    seed: Option<i64>,
    hops: Option<usize>,
    include_seed: bool,
    source: Option<i64>,
    dst_target: Option<i64>,
    weighted: bool,
    predicates: Vec<(String, String, Bound<'_, PyAny>)>,
    select: Vec<String>,
    order_by: Option<(String, bool)>,
    limit: Option<usize>,
    extract_subgraph: bool,
    aggregations: Vec<(String, String, Option<String>)>,
) -> PyResult<QuerySpec> {
    let q_target = match target {
        "nodes" => QueryTarget::Nodes,
        "edges" => QueryTarget::Edges,
        "neighbors" => {
            let s = seed.ok_or_else(|| PyValueError::new_err("neighbors query requires seed"))?;
            QueryTarget::Neighbors {
                seed: py_to_node_id(s)?,
                hops: hops.unwrap_or(1),
                include_seed,
            }
        }
        "shortest_path" => {
            let s = source
                .ok_or_else(|| PyValueError::new_err("shortest_path query requires source"))?;
            let t = dst_target
                .ok_or_else(|| PyValueError::new_err("shortest_path query requires target"))?;
            QueryTarget::ShortestPath {
                source: py_to_node_id(s)?,
                target: py_to_node_id(t)?,
                weighted,
            }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown query target '{target}'"
            )))
        }
    };

    let mut spec = QuerySpec::new(q_target);
    for (field_name, op_name, val_obj) in predicates {
        let pred = Predicate::Cmp {
            field: parse_field_ref(&field_name),
            op: parse_compare_op(&op_name)?,
            value: py_to_query_value(&val_obj)?,
        };
        spec = spec.with_predicate(pred);
    }
    if !select.is_empty() {
        spec = spec.with_select(select.iter().map(|s| parse_field_ref(s)).collect());
    }
    if let Some((field_name, desc)) = order_by {
        spec = spec.with_order_by(parse_field_ref(&field_name), desc);
    }
    if let Some(lim) = limit {
        spec = spec.with_limit(lim);
    }
    spec = spec.with_subgraph(extract_subgraph);

    for (alias, fn_name, field_opt) in aggregations {
        let agg = match fn_name.as_str() {
            "count" => Aggregation::Count,
            "sum" => Aggregation::Sum(parse_field_ref(
                field_opt
                    .as_deref()
                    .ok_or_else(|| PyValueError::new_err("sum aggregation requires field"))?,
            )),
            "min" => Aggregation::Min(parse_field_ref(
                field_opt
                    .as_deref()
                    .ok_or_else(|| PyValueError::new_err("min aggregation requires field"))?,
            )),
            "max" => Aggregation::Max(parse_field_ref(
                field_opt
                    .as_deref()
                    .ok_or_else(|| PyValueError::new_err("max aggregation requires field"))?,
            )),
            "mean" | "avg" => Aggregation::Mean(parse_field_ref(
                field_opt
                    .as_deref()
                    .ok_or_else(|| PyValueError::new_err("mean aggregation requires field"))?,
            )),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unsupported aggregation '{fn_name}'"
                )))
            }
        };
        spec = spec.with_aggregation(alias, agg);
    }

    Ok(spec)
}

pub fn query_result_to_py(
    py: Python<'_>,
    res: QueryResult,
    subgraph_cls: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("columns", res.columns)?;
    let rows_py = PyList::empty(py);
    for row in res.rows {
        let r_py = PyList::empty(py);
        for val in row {
            r_py.append(query_value_to_py(py, val)?)?;
        }
        rows_py.append(r_py)?;
    }
    d.set_item("rows", rows_py)?;
    if let Some(aggs) = res.aggregates {
        let agg_dict = PyDict::new(py);
        for (k, v) in aggs {
            agg_dict.set_item(k, v)?;
        }
        d.set_item("aggregates", agg_dict)?;
    } else {
        d.set_item("aggregates", py.None())?;
    }
    if let Some(sub) = subgraph_cls {
        d.set_item("subgraph", sub)?;
    } else {
        d.set_item("subgraph", py.None())?;
    }
    d.set_item("plan_summary", res.plan_summary)?;
    Ok(d.unbind())
}

/// Extracts a 1D numeric buffer into `Vec<usize>` (supporting uintp/uint32/int32/int64).
pub fn extract_1d_usize(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(buf) = PyBuffer::<usize>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            return Ok(buf.to_vec(py)?);
        }
    }
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            let v = buf.to_vec(py)?;
            return v
                .into_iter()
                .map(|x| {
                    usize::try_from(x).map_err(|_| PyValueError::new_err("negative index in array"))
                })
                .collect();
        }
    }
    if let Ok(buf) = PyBuffer::<u32>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            return Ok(buf.to_vec(py)?.into_iter().map(|x| x as usize).collect());
        }
    }
    if let Ok(buf) = PyBuffer::<i32>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            let v = buf.to_vec(py)?;
            return v
                .into_iter()
                .map(|x| {
                    usize::try_from(x).map_err(|_| PyValueError::new_err("negative index in array"))
                })
                .collect();
        }
    }
    let vals: Vec<i64> = obj.extract()?;
    vals.into_iter()
        .map(|x| usize::try_from(x).map_err(|_| PyValueError::new_err("negative index in array")))
        .collect()
}

/// Extracts a 1D numeric buffer into `Vec<NodeId>`.
pub fn extract_1d_node_ids(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<NodeId>> {
    if let Ok(buf) = PyBuffer::<u32>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            return buf
                .to_vec(py)?
                .into_iter()
                .map(|x| NodeId::try_from_usize(x as usize).map_err(crate::errors::graph_err_to_py))
                .collect();
        }
    }
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            return buf.to_vec(py)?.into_iter().map(py_to_node_id).collect();
        }
    }
    if let Ok(buf) = PyBuffer::<i32>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            return buf
                .to_vec(py)?
                .into_iter()
                .map(|x| py_to_node_id(x as i64))
                .collect();
        }
    }
    let vals: Vec<i64> = obj.extract()?;
    vals.into_iter().map(py_to_node_id).collect()
}

/// Extracts optional 1D weights into `Vec<f64>`.
pub fn extract_1d_weights(
    py: Python<'_>,
    weights_obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<f64>>> {
    let Some(w_any) = weights_obj else {
        return Ok(None);
    };
    if let Ok(buf) = PyBuffer::<f64>::get(w_any) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            return Ok(Some(buf.to_vec(py)?));
        }
    }
    if let Ok(buf) = PyBuffer::<f32>::get(w_any) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            return Ok(Some(buf.to_vec(py)?.into_iter().map(|x| x as f64).collect()));
        }
    }
    Ok(Some(w_any.extract::<Vec<f64>>()?))
}

/// Extracts separate 1D `(srcs, dsts, weights)` arrays into `ExtractedEdges`.
pub fn extract_edge_arrays(
    py: Python<'_>,
    srcs_obj: &Bound<'_, PyAny>,
    dsts_obj: &Bound<'_, PyAny>,
    weights_obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<ExtractedEdges> {
    let srcs = extract_1d_node_ids(py, srcs_obj)?;
    let dsts = extract_1d_node_ids(py, dsts_obj)?;
    if srcs.len() != dsts.len() {
        return Err(PyValueError::new_err(
            "srcs and dsts arrays must have the same length",
        ));
    }
    if let Some(ws) = extract_1d_weights(py, weights_obj)? {
        if ws.len() != srcs.len() {
            return Err(PyValueError::new_err(
                "weights length must match srcs/dsts length",
            ));
        }
        let edges = srcs
            .into_iter()
            .zip(dsts)
            .zip(ws)
            .map(|((u, v), w)| (u, v, w))
            .collect();
        Ok(ExtractedEdges::Weighted(edges))
    } else {
        Ok(ExtractedEdges::Unweighted(
            srcs.into_iter().zip(dsts).collect(),
        ))
    }
}

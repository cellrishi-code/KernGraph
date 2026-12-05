use std::collections::HashMap;
use std::mem::size_of;

use crate::error::{GraphError, Result};

/// Scalar typed property value stored in columnar property tables.
#[derive(Clone, Debug, PartialEq)]
pub enum PropertyValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
}

/// Logical type tag for a typed property column.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PropertyType {
    Int,
    Float,
    Bool,
    Str,
}

/// Columnar storage for a single named property over dense indices (`0..n`).
///
/// Missing entries are represented with `Option` or compact validity bitset;
/// columns are allocated lazily only when a property key is first set.
#[derive(Clone, Debug, PartialEq)]
pub enum PropertyColumn {
    Int(Vec<Option<i64>>),
    Float(Vec<Option<f64>>),
    Bool(Vec<Option<bool>>),
    Str(Vec<Option<String>>),
}

impl PropertyColumn {
    pub fn new(ty: PropertyType, len: usize) -> Self {
        match ty {
            PropertyType::Int => PropertyColumn::Int(vec![None; len]),
            PropertyType::Float => PropertyColumn::Float(vec![None; len]),
            PropertyType::Bool => PropertyColumn::Bool(vec![None; len]),
            PropertyType::Str => PropertyColumn::Str(vec![None; len]),
        }
    }

    pub fn property_type(&self) -> PropertyType {
        match self {
            PropertyColumn::Int(_) => PropertyType::Int,
            PropertyColumn::Float(_) => PropertyType::Float,
            PropertyColumn::Bool(_) => PropertyType::Bool,
            PropertyColumn::Str(_) => PropertyType::Str,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            PropertyColumn::Int(v) => v.len(),
            PropertyColumn::Float(v) => v.len(),
            PropertyColumn::Bool(v) => v.len(),
            PropertyColumn::Str(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn resize(&mut self, new_len: usize) {
        match self {
            PropertyColumn::Int(v) => v.resize(new_len, None),
            PropertyColumn::Float(v) => v.resize(new_len, None),
            PropertyColumn::Bool(v) => v.resize(new_len, None),
            PropertyColumn::Str(v) => v.resize(new_len, None),
        }
    }

    pub fn get(&self, index: usize) -> Option<PropertyValue> {
        match self {
            PropertyColumn::Int(v) => v.get(index).copied().flatten().map(PropertyValue::Int),
            PropertyColumn::Float(v) => v.get(index).copied().flatten().map(PropertyValue::Float),
            PropertyColumn::Bool(v) => v.get(index).copied().flatten().map(PropertyValue::Bool),
            PropertyColumn::Str(v) => v.get(index).and_then(|s| s.clone()).map(PropertyValue::Str),
        }
    }

    pub fn set(&mut self, index: usize, value: PropertyValue) -> Result<()> {
        if index >= self.len() {
            self.resize(index + 1);
        }
        match (self, value) {
            (PropertyColumn::Int(v), PropertyValue::Int(x)) => {
                v[index] = Some(x);
                Ok(())
            }
            (PropertyColumn::Float(v), PropertyValue::Float(x)) => {
                v[index] = Some(x);
                Ok(())
            }
            (PropertyColumn::Float(v), PropertyValue::Int(x)) => {
                v[index] = Some(x as f64);
                Ok(())
            }
            (PropertyColumn::Bool(v), PropertyValue::Bool(x)) => {
                v[index] = Some(x);
                Ok(())
            }
            (PropertyColumn::Str(v), PropertyValue::Str(x)) => {
                v[index] = Some(x);
                Ok(())
            }
            (col, val) => Err(GraphError::PropertyError(format!(
                "type mismatch: column is {:?}, got {:?}",
                col.property_type(),
                val
            ))),
        }
    }

    pub fn clear(&mut self, index: usize) {
        match self {
            PropertyColumn::Int(v) if index < v.len() => v[index] = None,
            PropertyColumn::Float(v) if index < v.len() => v[index] = None,
            PropertyColumn::Bool(v) if index < v.len() => v[index] = None,
            PropertyColumn::Str(v) if index < v.len() => v[index] = None,
            _ => {}
        }
    }

    pub fn memory_bytes(&self) -> usize {
        match self {
            PropertyColumn::Int(v) => v.capacity() * size_of::<Option<i64>>(),
            PropertyColumn::Float(v) => v.capacity() * size_of::<Option<f64>>(),
            PropertyColumn::Bool(v) => v.capacity() * size_of::<Option<bool>>(),
            PropertyColumn::Str(v) => {
                let base = v.capacity() * size_of::<Option<String>>();
                let heap: usize = v
                    .iter()
                    .filter_map(|s| s.as_ref())
                    .map(|s| s.capacity())
                    .sum();
                base + heap
            }
        }
    }
}

/// Lazy columnar property store. Allocates zero columns until a property is set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TypedPropertyStore {
    columns: HashMap<String, PropertyColumn>,
    num_rows: usize,
}

impl TypedPropertyStore {
    pub fn new(num_rows: usize) -> Self {
        Self {
            columns: HashMap::new(),
            num_rows,
        }
    }

    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    pub fn resize(&mut self, new_rows: usize) {
        self.num_rows = new_rows;
        for col in self.columns.values_mut() {
            col.resize(new_rows);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.columns.keys().map(|s| s.as_str())
    }

    pub fn column(&self, name: &str) -> Option<&PropertyColumn> {
        self.columns.get(name)
    }

    pub fn set(&mut self, key: &str, index: usize, value: PropertyValue) -> Result<()> {
        if index >= self.num_rows {
            self.resize(index + 1);
        }
        if let Some(col) = self.columns.get_mut(key) {
            col.set(index, value)
        } else {
            let ty = match &value {
                PropertyValue::Int(_) => PropertyType::Int,
                PropertyValue::Float(_) => PropertyType::Float,
                PropertyValue::Bool(_) => PropertyType::Bool,
                PropertyValue::Str(_) => PropertyType::Str,
            };
            let mut col = PropertyColumn::new(ty, self.num_rows);
            col.set(index, value)?;
            self.columns.insert(key.to_string(), col);
            Ok(())
        }
    }

    pub fn get(&self, key: &str, index: usize) -> Option<PropertyValue> {
        self.columns.get(key).and_then(|c| c.get(index))
    }

    pub fn clear_row(&mut self, index: usize) {
        for col in self.columns.values_mut() {
            col.clear(index);
        }
    }

    pub fn columns_map(&self) -> &HashMap<String, PropertyColumn> {
        &self.columns
    }

    pub fn insert_column(&mut self, name: String, mut col: PropertyColumn) {
        if col.len() < self.num_rows {
            col.resize(self.num_rows);
        }
        self.columns.insert(name, col);
    }

    pub fn memory_bytes(&self) -> usize {
        if self.columns.is_empty() {
            return 0;
        }
        let map_overhead =
            self.columns.capacity() * (size_of::<String>() + size_of::<PropertyColumn>() + 8);
        let keys_and_cols: usize = self
            .columns
            .iter()
            .map(|(k, v)| k.capacity() + v.memory_bytes())
            .sum();
        map_overhead + keys_and_cols
    }
}

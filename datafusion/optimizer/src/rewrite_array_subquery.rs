// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Optimizer rule rewriting `ArraySubquery` expressions (e.g.
//! `ARRAY(SELECT ...)`) into `ScalarSubquery` expressions that use
//! `array_agg` to collect the inner rows into an array.

use crate::{OptimizerConfig, OptimizerRule};
use datafusion_common::tree_node::{Transformed, TreeNode};
use datafusion_common::{Column, Result, internal_err};
use datafusion_expr::logical_plan::builder::LogicalPlanBuilder;
use datafusion_expr::logical_plan::Subquery;
use datafusion_expr::{col, Expr, LogicalPlan};
use std::sync::Arc;

/// Rewrite `ArraySubquery` expressions to `ScalarSubquery` expressions
/// that wrap the inner query with `array_agg()`.
///
/// For example:
/// ```sql
/// ARRAY(SELECT id FROM t WHERE id > 1)
/// ```
/// becomes:
/// ```sql
/// (SELECT array_agg(id) FROM t WHERE id > 1)
/// ```
///
/// After this rule runs, the standard `ScalarSubqueryToJoin` rule can
/// decorrelate the resulting scalar subquery.
#[derive(Debug, Default)]
pub struct RewriteArraySubquery;

impl RewriteArraySubquery {
    pub fn new() -> Self {
        Self
    }
}

impl OptimizerRule for RewriteArraySubquery {
    fn name(&self) -> &str {
        "rewrite_array_subquery"
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        let Some(registry) = config.function_registry() else {
            return Ok(Transformed::no(plan));
        };
        let array_agg = registry.udaf("array_agg")?;

        plan.transform_up_with_subqueries(|plan| {
            plan.map_expressions(|expr| {
                expr.transform_up(|expr| match expr {
                    Expr::ArraySubquery(subquery) => {
                        let rewritten =
                            rewrite_array_subquery(subquery, &array_agg)?;
                        Ok(Transformed::yes(rewritten))
                    }
                    _ => Ok(Transformed::no(expr)),
                })
            })
        })
    }
}

/// Rewrite an `ArraySubquery` into a `ScalarSubquery` that wraps the
/// inner plan with `array_agg(column)`.
///
/// The inner subquery plan is expected to produce a single column.
/// The rewritten plan aggregates all rows of that column into an array.
fn rewrite_array_subquery(
    subquery: Subquery,
    array_agg: &Arc<datafusion_expr::AggregateUDF>,
) -> Result<Expr> {
    let inner_plan = Arc::unwrap_or_clone(subquery.subquery);
    let schema = inner_plan.schema();

    if schema.fields().is_empty() {
        return internal_err!(
            "ArraySubquery inner plan has no columns"
        );
    }

    let (qualifier, field) = schema.qualified_field(0);
    let original_name = field.name().clone();
    let inner_col = col(Column::from((qualifier, field)));

    // Wrap the inner plan with array_agg and alias the result to
    // preserve the original field name from the inner subquery.
    let agg_expr = array_agg.call(vec![inner_col]).alias(&original_name);
    let agg_plan = LogicalPlanBuilder::from(inner_plan)
        .aggregate(Vec::<Expr>::new(), vec![agg_expr])?
        .build()?;

    Ok(Expr::ScalarSubquery(Subquery {
        subquery: Arc::new(agg_plan),
        outer_ref_columns: subquery.outer_ref_columns,
        spans: subquery.spans,
    }))
}

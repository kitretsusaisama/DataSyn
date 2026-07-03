"""Built-in StepHandler implementations.

Each module in this package wraps one of the production dataSyn operations
(dataSyn.dedup.run, dataSyn.models.inference, dataSyn.pipeline.answer, ...)
so it can be invoked as a step in a typed pipeline DAG. The
dataSyn.pipeline.handlers.registry.default_handlers function returns a
mapping from PipelineStepKind.value to handler suitable for use with
dataSyn.pipeline.executor.run_pipeline.

Handlers read their dependencies from ctx.inputs:

- the outputs of upstream steps are available by step name;
- the run-wide StepContext __initial__ key carries the initial_context
  passed to run_pipeline. Built-in handlers conventionally look up
  "storage" from this dict.

The built-in handlers are intentionally thin: they translate the
context into the right arguments for the existing production functions
and return the result. They do not implement any caching, retry, or
budget logic of their own; the executor owns those concerns.
"""

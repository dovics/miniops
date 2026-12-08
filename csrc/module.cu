// The one place the extension module is defined.
//
// Every operator translation unit exposes a `bind_<op>(module&)` and nothing
// else.  Two units each carrying a PYBIND11_MODULE block is a duplicate
// `PyInit_<name>` symbol at link time, so exactly one file may own it — and it
// belongs to a file whose whole job is registration, not to whichever operator
// happened to be written first.  Adding an operator is then one line here
// plus its own `bind_<op>`; no existing operator file needs to change.

#include <torch/extension.h>

void bind_softmax(pybind11::module& m);
void bind_rmsnorm(pybind11::module& m);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  bind_softmax(m);
  bind_rmsnorm(m);
}

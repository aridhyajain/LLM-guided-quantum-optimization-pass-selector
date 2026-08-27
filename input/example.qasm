OPENQASM 2.0;
include "qelib1.inc";

qreg q[2];

h q[0];
h q[0];
x q[1];
x q[1];
rz(0.349066) q[0];
rz(0.523599) q[0];
cx q[0],q[1];

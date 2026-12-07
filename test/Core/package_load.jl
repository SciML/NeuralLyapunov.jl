using Test: @test
using NeuralPDE: NeuralPDE

@info "Resolved NeuralPDE version" version = Base.pkgversion(NeuralPDE)

using NeuralLyapunov: NeuralLyapunov

@test isdefined(NeuralLyapunov, :NeuralLyapunovPDESystem)

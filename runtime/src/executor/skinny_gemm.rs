//! CLI values for the retired Qwen skinny BF16 GEMM option.

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SkinnyBf16Mode {
    #[default]
    Off,
    Scalar,
    TcReg,
    Auto,
}

impl SkinnyBf16Mode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "off" => Ok(Self::Off),
            "scalar" => Ok(Self::Scalar),
            "tc-reg" => Ok(Self::TcReg),
            "auto" => Ok(Self::Auto),
            _ => Err("--qwen-skinny-bf16 must be off, scalar, tc-reg or auto".to_owned()),
        }
    }

    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

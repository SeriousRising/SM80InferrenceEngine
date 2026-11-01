use super::ExecutorError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Grid([Expr; 3]);

#[derive(Clone, Debug, Eq, PartialEq)]
enum Expr {
    Constant(u64),
    Variable(Variable),
    Multiply(Box<Self>, Box<Self>),
    Cdiv(Box<Self>, Box<Self>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Variable {
    M,
    B,
    N,
}

#[derive(Clone, Copy)]
pub(crate) struct GridVariables {
    pub m: u32,
    pub b: u32,
    pub n: u32,
}

impl Grid {
    pub(crate) fn parse(text: &str) -> Result<Self, ExecutorError> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            position: 0,
        };
        parser.expect(b'(')?;
        let x = parser.expression(0)?;
        parser.expect(b',')?;
        let y = parser.expression(0)?;
        parser.expect(b',')?;
        let z = parser.expression(0)?;
        parser.expect(b')')?;
        parser.whitespace();
        if parser.position != parser.bytes.len() {
            return Err(ExecutorError::GridSyntax(text.to_owned()));
        }
        let grid = Self([x, y, z]);
        grid.evaluate(GridVariables { m: 1, b: 1, n: 1 })?;
        Ok(grid)
    }

    pub(crate) fn evaluate(&self, variables: GridVariables) -> Result<[u32; 3], ExecutorError> {
        let values = [&self.0[0], &self.0[1], &self.0[2]].map(|expression| {
            let value = expression.evaluate(variables)?;
            u32::try_from(value).map_err(|_| ExecutorError::GridOverflow)
        });
        let [x, y, z] = values;
        let grid = [x?, y?, z?];
        if grid.contains(&0) {
            return Err(ExecutorError::GridOverflow);
        }
        Ok(grid)
    }
}

impl Expr {
    fn evaluate(&self, variables: GridVariables) -> Result<u64, ExecutorError> {
        match self {
            Self::Constant(value) => Ok(*value),
            Self::Variable(Variable::M) => Ok(u64::from(variables.m)),
            Self::Variable(Variable::B) => Ok(u64::from(variables.b)),
            Self::Variable(Variable::N) => Ok(u64::from(variables.n)),
            Self::Multiply(left, right) => left
                .evaluate(variables)?
                .checked_mul(right.evaluate(variables)?)
                .ok_or(ExecutorError::GridOverflow),
            Self::Cdiv(numerator, denominator) => {
                let numerator = numerator.evaluate(variables)?;
                let denominator = denominator.evaluate(variables)?;
                if denominator == 0 {
                    return Err(ExecutorError::GridOverflow);
                }
                numerator
                    .checked_add(denominator - 1)
                    .map(|value| value / denominator)
                    .ok_or(ExecutorError::GridOverflow)
            }
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl Parser<'_> {
    fn expression(&mut self, depth: usize) -> Result<Expr, ExecutorError> {
        if depth > 16 {
            return Err(ExecutorError::GridSyntax(
                "grid nesting exceeds 16".to_owned(),
            ));
        }
        let mut expression = self.primary(depth)?;
        loop {
            self.whitespace();
            if !self.consume(b'*') {
                return Ok(expression);
            }
            let right = self.primary(depth)?;
            expression = Expr::Multiply(Box::new(expression), Box::new(right));
        }
    }

    fn primary(&mut self, depth: usize) -> Result<Expr, ExecutorError> {
        self.whitespace();
        if self.consume_word(b"cdiv") {
            self.expect(b'(')?;
            let numerator = self.expression(depth + 1)?;
            self.expect(b',')?;
            let denominator = self.expression(depth + 1)?;
            self.expect(b')')?;
            return Ok(Expr::Cdiv(Box::new(numerator), Box::new(denominator)));
        }
        for (name, variable) in [
            (b'M', Variable::M),
            (b'B', Variable::B),
            (b'N', Variable::N),
        ] {
            if self.consume(name) {
                return Ok(Expr::Variable(variable));
            }
        }
        let start = self.position;
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_digit)
        {
            self.position += 1;
        }
        if start == self.position {
            return Err(ExecutorError::GridSyntax(self.remaining()));
        }
        let value = std::str::from_utf8(&self.bytes[start..self.position])
            .ok()
            .and_then(|text| text.parse::<u64>().ok())
            .filter(|value| *value > 0)
            .ok_or_else(|| ExecutorError::GridSyntax(self.remaining()))?;
        Ok(Expr::Constant(value))
    }

    fn remaining(&self) -> String {
        String::from_utf8_lossy(&self.bytes[self.position..]).into_owned()
    }

    fn whitespace(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.position += 1;
        }
    }

    fn consume(&mut self, expected: u8) -> bool {
        self.whitespace();
        if self.bytes.get(self.position) == Some(&expected) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn consume_word(&mut self, expected: &[u8]) -> bool {
        self.whitespace();
        if self
            .bytes
            .get(self.position..self.position + expected.len())
            == Some(expected)
        {
            self.position += expected.len();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), ExecutorError> {
        if self.consume(expected) {
            Ok(())
        } else {
            Err(ExecutorError::GridSyntax(self.remaining()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Grid, GridVariables};
    use crate::executor::ExecutorError;

    #[test]
    fn evaluates_only_the_manifest_grammar() {
        let grid = Grid::parse(" (cdiv(M, 16), M * 10 * 20, B * 48) ").unwrap();
        assert_eq!(
            grid.evaluate(GridVariables { m: 5, b: 2, n: 0 }).unwrap(),
            [1, 1000, 96]
        );
        for invalid in [
            "(M + 1, 1, 1)",
            "(M / 2, 1, 1)",
            "(cdiv(M, 0), 1, 1)",
            "(M, 1)",
            "(M, 1, 1) trailing",
            "(0, 1, 1)",
            "(X, 1, 1)",
        ] {
            assert!(matches!(
                Grid::parse(invalid),
                Err(ExecutorError::GridSyntax(_) | ExecutorError::GridOverflow)
            ));
        }
    }
}

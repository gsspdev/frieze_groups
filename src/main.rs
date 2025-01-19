use std::f64::consts::PI;

use image::{Rgb, RgbImage};
use imageproc::drawing::draw_polygon_mut;
use imageproc::point::Point;

// ==================================
// Transformation definition
// ==================================

#[derive(Debug, Clone, Copy)]
struct Transformation {
    // 2x2 matrix in row-major order: [m00, m01, m10, m11]
    m: [f64; 4],
    // translation vector (tx, ty)
    t: (f64, f64),
}

impl Transformation {
    /// Identity
    fn identity() -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 1.0],
            t: (0.0, 0.0),
        }
    }

    /// Apply to a point
    fn apply(&self, (x, y): (f64, f64)) -> (f64, f64) {
        let x_new = self.m[0] * x + self.m[1] * y + self.t.0;
        let y_new = self.m[2] * x + self.m[3] * y + self.t.1;
        (x_new, y_new)
    }

    /// Compose: self * other  (applied as self(other(x)))
    fn compose(&self, other: &Transformation) -> Self {
        // new_matrix = self.m * other.m
        let m00 = self.m[0] * other.m[0] + self.m[1] * other.m[2];
        let m01 = self.m[0] * other.m[1] + self.m[1] * other.m[3];
        let m10 = self.m[2] * other.m[0] + self.m[3] * other.m[2];
        let m11 = self.m[2] * other.m[1] + self.m[3] * other.m[3];

        // new_translation = self.m * other.t + self.t
        let tx = self.m[0] * other.t.0 + self.m[1] * other.t.1 + self.t.0;
        let ty = self.m[2] * other.t.0 + self.m[3] * other.t.1 + self.t.1;

        Self {
            m: [m00, m01, m10, m11],
            t: (tx, ty),
        }
    }

    /// Pure translation
    fn translation(tx: f64, ty: f64) -> Self {
        Self {
            m: [1.0, 0.0, 0.0, 1.0],
            t: (tx, ty),
        }
    }

    /// Reflection across x-axis
    fn reflection_x_axis() -> Self {
        Self {
            m: [1.0, 0.0, 0.0, -1.0],
            t: (0.0, 0.0),
        }
    }

    /// Reflection across y-axis
    fn reflection_y_axis() -> Self {
        Self {
            m: [-1.0, 0.0, 0.0, 1.0],
            t: (0.0, 0.0),
        }
    }

    /// 180-degree rotation around origin
    fn rotation_180() -> Self {
        Self {
            m: [-1.0, 0.0, 0.0, -1.0],
            t: (0.0, 0.0),
        }
    }

    /// Glide reflection: reflection across x-axis, then translate
    fn glide_reflection(translation_x: f64) -> Self {
        // reflection_x_axis, then translation
        Self::translation(translation_x, 0.0).compose(&Self::reflection_x_axis())
    }
}

// ==================================
// Frieze group generators
// ==================================

/// 1. p1 (Translation only)
fn frieze_p1() -> Vec<Transformation> {
    vec![Transformation::translation(1.0, 0.0)]
}

/// 2. p1m1 (Horizontal reflection + translation)
fn frieze_p1m1() -> Vec<Transformation> {
    vec![
        Transformation::translation(1.0, 0.0),
        Transformation::reflection_x_axis(),
    ]
}

/// 3. p1g1 (Glide reflection + translation)
fn frieze_p1g1() -> Vec<Transformation> {
    vec![
        Transformation::translation(1.0, 0.0),
        Transformation::glide_reflection(0.5),
    ]
}

/// 4. p2 (180-degree rotation + translation)
fn frieze_p2() -> Vec<Transformation> {
    vec![
        Transformation::translation(1.0, 0.0),
        Transformation::rotation_180(),
    ]
}

/// 5. pmg (Reflection across vertical axis + ???).
///    Typically, we can use T(1,0), reflection_y, reflection_x, or a combination
fn frieze_pmg() -> Vec<Transformation> {
    vec![
        Transformation::translation(1.0, 0.0),
        Transformation::reflection_y_axis(),
        Transformation::reflection_x_axis(),
    ]
}

/// 6. pmm2 (Reflections across x-axis and y-axis + translation)
fn frieze_pmm2() -> Vec<Transformation> {
    vec![
        Transformation::translation(1.0, 0.0),
        Transformation::reflection_x_axis(),
        Transformation::reflection_y_axis(),
    ]
}

/// 7. pma2 (aka pmg2 in some texts)
///    reflection_x, 180-rotation, translation
fn frieze_pma2() -> Vec<Transformation> {
    vec![
        Transformation::translation(1.0, 0.0),
        Transformation::reflection_x_axis(),
        Transformation::rotation_180(),
    ]
}

// Generate a finite sampling of the frieze group transformations
fn generate_frieze_group(generators: &[Transformation], range: i32) -> Vec<Transformation> {
    if generators.is_empty() {
        return vec![Transformation::identity()];
    }

    // We'll assume the first is T(1, 0)
    let translation = generators[0];
    let mut transforms = Vec::new();

    for n in -range..=range {
        // T^n
        let mut tn = Transformation::identity();
        if n > 0 {
            for _ in 0..n {
                tn = tn.compose(&translation);
            }
        } else if n < 0 {
            // inverse is T(-1, 0)
            let inv = Transformation::translation(-1.0, 0.0);
            for _ in 0..(-n) {
                tn = tn.compose(&inv);
            }
        }

        // Add T^n alone
        transforms.push(tn.clone());

        // Compose T^n with other generators
        for g in generators.iter().skip(1) {
            transforms.push(tn.compose(g));
        }
    }

    transforms
}

// ==================================
// Visualization logic
// ==================================

/// Create a “flower” shape (just a small polygon) in local coordinates
/// around (0,0). We'll sample a shape that looks like a multi-lobed petal.
fn create_flower_polygon(num_petals: usize, radius: f64) -> Vec<(f64, f64)> {
    // A simple approach: for each petal, we do 2 or 3 points with arcs.
    // For demonstration, let's just do a polar param shape.
    // We'll do a circle with a sinusoidal radial variation.
    let steps = 200; // how many steps around the circle
    let mut polygon = Vec::with_capacity(steps);
    for i in 0..steps {
        let theta = 2.0 * PI * (i as f64) / (steps as f64);
        // radial variation to create "petals"
        let r = radius * (1.0 + 0.2 * (num_petals as f64) * (theta * (num_petals as f64)).sin());
        let x = r * theta.cos();
        let y = r * theta.sin();
        polygon.push((x, y));
    }
    polygon
}

/// Convert from our “world coordinates” (x,y) to image pixel coordinates
/// For example, map x in [-5,5], y in [-3,3] to a certain image size.
fn world_to_image(
    x: f64,
    y: f64,
    width: u32,
    height: u32,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) -> (i32, i32) {
    // We assume y goes from top to bottom in the image, but we can invert if we like.
    let px = ((x - x_min) / (x_max - x_min) * (width as f64)) as i32;
    // We'll invert the y so that y_min is at the bottom, y_max at the top
    let py = (height as f64 - (y - y_min) / (y_max - y_min) * (height as f64)) as i32;
    (px, py)
}

/// Draw a filled polygon (the shape) into the image buffer, with a given color.
fn draw_shape(
    image: &mut RgbImage,
    shape: &[(f64, f64)],
    color: Rgb<u8>,
    width: u32,
    height: u32,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
) {
    // Convert shape to integer Points
    let points: Vec<Point<i32>> = shape
        .iter()
        .map(|&(sx, sy)| {
            let (px, py) = world_to_image(sx, sy, width, height, x_min, x_max, y_min, y_max);
            Point::new(px, py)
        })
        .collect();

    // Use imageproc's draw_polygon_mut to fill it
    draw_polygon_mut(image, &points, color);
}

/// For each frieze group, we will:
///   1. Generate a finite set of transformations
///   2. Apply each transformation to our “flower” polygon
///   3. Draw the result in an image
///   4. Save as PNG
fn main() {
    let groups = vec![
        ("p1", frieze_p1()),
        ("p1m1", frieze_p1m1()),
        ("p1g1", frieze_p1g1()),
        ("p2", frieze_p2()),
        ("pmg", frieze_pmg()),
        ("pmm2", frieze_pmm2()),
        ("pma2", frieze_pma2()),
    ];

    // Create our base shape (flower) around the origin
    let flower = create_flower_polygon(5, 0.4); // 5 petals, radius = 0.4

    // We'll define a “view” region in world coordinates
    let x_min = -5.0;
    let x_max = 5.0;
    let y_min = -2.5;
    let y_max = 2.5;

    // Image resolution
    let width = 1000;
    let height = 500;

    // For each group, produce an image
    let range = 5; // how many translations to the left/right we apply

    for (name, gens) in groups {
        // Start with a blank white image
        let mut image = RgbImage::from_pixel(width, height, Rgb([255, 255, 255]));

        // Generate transformations
        let transforms = generate_frieze_group(&gens, range);

        // For coloring variety, pick a random-ish color for each transform
        // (just to see differences) — or we could fix a single color
        for (i, t) in transforms.iter().enumerate() {
            // create a transformed polygon
            let mut transformed_polygon = Vec::new();
            for &p in &flower {
                transformed_polygon.push(t.apply(p));
            }

            // pick a color
            let c = (50 + (i * 30) % 200) as u8;
            let color = Rgb([c, 100, 200]);

            // draw
            draw_shape(
                &mut image,
                &transformed_polygon,
                color,
                width,
                height,
                x_min,
                x_max,
                y_min,
                y_max,
            );
        }

        // Save PNG
        let filename = format!("frieze_{}.png", name);
        println!("Saving {}", filename);
        image.save(&filename).unwrap();
    }

    println!("All images generated!");
}

-- Slotor schema v3: geometry of the special pieces (D40).
-- overhang_mm = part of the body that sticks out beyond the rail on ONE side of a straight piece (pit lane side
--               lane, Control Unit block). The side is chosen at placement time (mirrored = right of travel).
-- hand        = for a lane-changing curve (a straight section followed by a curve section, sold as one unit):
--               the side the curve bends to when the straight section comes first. NULL for every other piece.

ALTER TABLE piece_type ADD COLUMN overhang_mm REAL CHECK (overhang_mm IS NULL OR overhang_mm > 0);
ALTER TABLE piece_type ADD COLUMN hand TEXT CHECK (hand IS NULL OR hand IN ('left','right'));
